#![forbid(unsafe_code)]
//! Dual-space color analysis, conditional JPEG denoising, quantization,
//! spatial MRF cleanup, sub-pixel unmixing, gradient detection, and diagnostics.

pub mod colorspace;
pub mod config;
pub mod corpus;
pub mod denoise;
pub mod diagnostics;
pub mod error;
pub mod gradient_detect;
pub mod island_cleanup;
pub mod metrics;
pub mod quantize_kmeans;
pub mod quantize_wu;
pub mod segment_mrf;
pub mod unmix;
pub mod visualize;

use std::path::Path;

use kurva_types::IndexedRaster;

use crate::colorspace::WorkingBuffer;
use crate::config::resolve_params;
use crate::denoise::apply_conditional_denoise;
use crate::diagnostics::analyze_image;
use crate::gradient_detect::detect_gradient_candidates;
use crate::island_cleanup::cleanup_micro_islands;
use crate::quantize_kmeans::quantize_buffer;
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

    let mut quantized = quantize_buffer(&buf, &params);
    relax_labels_mrf(
        &buf,
        &quantized.palette_lab,
        &mut quantized.indices,
        &analysis.stroke_mask,
        &params,
    );
    cleanup_micro_islands(
        buf.width,
        buf.height,
        &quantized.palette_lab,
        &mut quantized.indices,
        &analysis.stroke_mask,
        params.min_island_area,
    );

    let unmix_samples = if config.enable_unmix {
        compute_boundary_unmix(&buf, &quantized.palette_rgb, &quantized.indices)
    } else {
        Vec::new()
    };

    let gradient_candidates = if config.detect_gradients {
        detect_gradient_candidates(&buf, &quantized.indices)
    } else {
        Vec::new()
    };

    let raster = IndexedRaster {
        width: buf.width,
        height: buf.height,
        palette: quantized.palette_rgb,
        indices: quantized.indices,
        alpha_map: buf.alpha,
        unmix_samples,
        gradient_candidates,
        diagnostics: Some(analysis.diagnostics),
    };
    raster.validate()?;
    Ok(raster)
}
