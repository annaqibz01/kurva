#![forbid(unsafe_code)]
//! Dual-space color analysis, modern hybrid JPEG preprocessing (directional 8x8 deblocking,
//! CfL guided filter, mode-aware L0/TV ringing suppression), translucent shadow separation,
//! plateau-first quantization, seeded watershed region growing, pairwise convexity gating,
//! boundary-sandwiched speckle cleanup, unmixing, and 6-panel diagnostic visualization.

pub mod alpha_layer;
pub mod colorspace;
pub mod config;
pub mod convex_gate;
pub mod corpus;
pub mod denoise;
pub mod diagnostics;
pub mod diagnostics_photo;
pub mod error;
pub mod gradient_detect;
pub mod histogram_srgb;
pub mod island_cleanup;
pub mod metrics;
pub mod palette_prune;
pub mod plateau_seed;
pub mod preprocess_cfl;
pub mod preprocess_deblock;
pub mod preprocess_tv;
pub mod quantize_bins;
pub mod quantize_kmeans;
pub mod quantize_wu;
pub mod region_grow;
pub mod segment_mrf;
pub mod unmix;
pub mod visualize;

use std::path::Path;

use kurva_types::{ImageDiagnostics, IndexedRaster};

use crate::alpha_layer::{
    build_opaque_working_buffer, finalize_translucent_labels, separate_translucent_pixels,
};
use crate::colorspace::WorkingBuffer;
use crate::config::resolve_params;
use crate::convex_gate::apply_convex_gate;
use crate::denoise::apply_conditional_denoise;
use crate::diagnostics::{analyze_image, build_stroke_mask};
use crate::gradient_detect::{detect_gradient_candidates, detect_gradient_candidates_from_regions};
use crate::island_cleanup::{cleanup_and_extract_regions, prune_unused_palette_entries};
use crate::plateau_seed::{build_plateau_mask, compute_tau_flat_srgb};
use crate::quantize_kmeans::quantize_from_srgb_histogram;
use crate::region_grow::grow_regions_watershed;
use crate::segment_mrf::relax_labels_mrf;
use crate::unmix::compute_boundary_unmix;

pub use config::{ColorConfig, DenoisePolicy, ResolvedParams};
pub use error::ColorError;
pub use metrics::{evaluate_quality, reconstruct_rgb, ColorQualityReport};
pub use visualize::render_contact_sheet;

/// Process an RGBA image file from disk through the full `kurva-color` pipeline.
pub fn process_file(path: &Path, config: &ColorConfig) -> Result<IndexedRaster, ColorError> {
    let img = image::open(path)?.to_rgba8();
    process_rgba(&img, config)
}

/// Run only the analysis and conditional hybrid preprocessing stage, returning the
/// preprocessed RGBA image alongside its diagnostics for visual inspection.
pub fn preprocess_rgba(
    rgba: &image::RgbaImage,
    config: &ColorConfig,
) -> Result<(image::RgbaImage, ImageDiagnostics), ColorError> {
    config.validate()?;
    let mut buf = WorkingBuffer::from_rgba(rgba)?;
    let mut analysis = analyze_image(&buf, config.mode, config.level);
    let params = resolve_params(
        analysis.diagnostics.resolved_mode,
        analysis.diagnostics.resolved_level,
        config.max_colors_override,
    );
    apply_conditional_denoise(
        &mut buf,
        &mut analysis.diagnostics,
        &analysis.stroke_mask,
        config.denoise_override,
        params.denoise_bias,
    );

    let mut out = image::RgbaImage::new(buf.width, buf.height);
    for (i, px) in out.pixels_mut().enumerate() {
        let [r, g, b] = buf.srgb[i];
        *px = image::Rgba([r, g, b, buf.alpha[i]]);
    }
    Ok((out, analysis.diagnostics))
}

/// Process an in-memory `image::RgbaImage` into a validated hybrid [`IndexedRaster`].
pub fn process_rgba(
    rgba: &image::RgbaImage,
    config: &ColorConfig,
) -> Result<IndexedRaster, ColorError> {
    config.validate()?;
    let mut buf = WorkingBuffer::from_rgba(rgba)?;
    let mut analysis = analyze_image(&buf, config.mode, config.level);
    let params = resolve_params(
        analysis.diagnostics.resolved_mode,
        analysis.diagnostics.resolved_level,
        config.max_colors_override,
    );

    apply_conditional_denoise(
        &mut buf,
        &mut analysis.diagnostics,
        &analysis.stroke_mask,
        config.denoise_override,
        params.denoise_bias,
    );

    // Rebuild stroke_mask after denoising so JPEG ringing artifacts are not locked as strokes.
    let stroke_mask = if analysis.diagnostics.denoise_applied {
        build_stroke_mask(&buf)
    } else {
        analysis.stroke_mask
    };

    // T-01: isolate translucent soft shadows from opaque vector regions & 1-px AA borders.
    let sep = separate_translucent_pixels(rgba, &buf);
    let opaque_buf = build_opaque_working_buffer(&buf, &sep);

    let tau_flat_srgb = compute_tau_flat_srgb(
        analysis.noise_floor_srgb,
        analysis.diagnostics.denoise_applied,
    );
    let core_mask = build_plateau_mask(&opaque_buf, &stroke_mask, tau_flat_srgb);
    let mut quantized = quantize_from_srgb_histogram(
        &opaque_buf,
        &core_mask,
        analysis.diagnostics.resolved_mode,
        analysis.noise_floor_srgb,
        &params,
    );
    quantized.indices = grow_regions_watershed(&opaque_buf, &quantized.palette_rgb, &core_mask);

    // Structural fix: Active-Set MRF smooths speckle first, then Convex Gate cleans AA edges.
    relax_labels_mrf(
        &opaque_buf,
        &quantized.palette_rgb,
        &mut quantized.indices,
        &stroke_mask,
        &params,
    );
    apply_convex_gate(
        &opaque_buf,
        &quantized.palette_rgb,
        &mut quantized.indices,
        &stroke_mask,
        0.065,
    );
    // Cleanup micro-islands + sandwiched speckles reusing one ComponentWorkspace.
    let regions = cleanup_and_extract_regions(
        opaque_buf.width,
        opaque_buf.height,
        &quantized.palette_rgb,
        &mut quantized.indices,
        &stroke_mask,
        params.min_island_area,
        analysis.noise_floor_srgb,
        24,
        4,
    );

    // Prune dead palette entries (count == 0) and canonically re-index labels.
    prune_unused_palette_entries(&mut quantized.palette_rgb, &mut quantized.indices);

    // Snap 1-px AA alpha borders to adjacent opaque labels and keep shadows as TRANSPARENT_INDEX.
    let labels_modified_by_alpha = sep.has_aa_border || sep.has_translucent;
    finalize_translucent_labels(buf.width, buf.height, &mut quantized.indices, &sep);

    let unmix_samples = if config.enable_unmix {
        compute_boundary_unmix(&opaque_buf, &quantized.palette_rgb, &quantized.indices)
    } else {
        Vec::new()
    };

    let gradient_candidates = if config.detect_gradients {
        if labels_modified_by_alpha {
            detect_gradient_candidates(&opaque_buf, &quantized.indices)
        } else {
            detect_gradient_candidates_from_regions(&opaque_buf, &regions)
        }
    } else {
        Vec::new()
    };

    let raster = IndexedRaster {
        width: buf.width,
        height: buf.height,
        palette: quantized.palette_rgb,
        indices: quantized.indices,
        alpha_map: buf.alpha,
        translucent_mask: sep.translucent_mask,
        translucent_rgb: sep.translucent_rgb,
        unmix_samples,
        gradient_candidates,
        diagnostics: Some(analysis.diagnostics),
    };
    raster.validate()?;
    Ok(raster)
}
