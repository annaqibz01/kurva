//! Internal quantization pipeline orchestration.

use kurva_types::IndexedRaster;

use crate::alpha::AlphaMap;
use crate::analyze::{self, AutoTuning, ImageDiagnostics};
use crate::error::ColorError;
use crate::{
    denoise, gradient, guided, halo, halo_sliver, oklab, palette, refine, region, unmix,
    QuantizeOptions, MAX_PALETTE_SIZE,
};

pub(crate) fn validate_dims(
    bytes_len: usize,
    width: usize,
    height: usize,
    channels: usize,
    max_colors: usize,
) -> Result<(), ColorError> {
    if max_colors == 0 || max_colors > MAX_PALETTE_SIZE {
        return Err(ColorError::InvalidPaletteSize(max_colors));
    }
    if width == 0 || height == 0 {
        return Err(ColorError::InvalidBufferSize);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(ColorError::InvalidBufferSize)?;
    if bytes_len != expected {
        return Err(ColorError::InvalidBufferSize);
    }
    Ok(())
}

pub(crate) fn build_repaired_rgba(rgb_bytes: &[u8], alpha: &AlphaMap) -> Vec<u8> {
    let mut out = Vec::with_capacity(alpha.alphas.len() * 4);
    for (rgb, &a) in rgb_bytes.as_chunks::<3>().0.iter().zip(alpha.alphas.iter()) {
        out.push(rgb[0]);
        out.push(rgb[1]);
        out.push(rgb[2]);
        out.push(a);
    }
    out
}

pub(crate) fn run_pipeline(
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    options: QuantizeOptions,
) -> Result<(IndexedRaster, ImageDiagnostics, AutoTuning), ColorError> {
    let raw_lab = oklab::raster(rgb_bytes);
    let (lab, jpeg_noise_score) = denoise::maybe_denoise(&raw_lab, alpha, width, height);
    let ridge_mask = crate::aa_ridge_unmix::detect_morphological_ridges(&lab, alpha, width, height);
    let mut grad_map = gradient::classify(&lab, alpha, width, height);
    if jpeg_noise_score < 0.00055 {
        for (i, &is_ridge) in ridge_mask.iter().enumerate() {
            if is_ridge {
                grad_map.protected_valleys[i] = true;
                grad_map.thin_strokes[i] = true;
            }
        }
    }
    let region_map = region::extract(&lab, rgb_bytes, &grad_map, alpha, width, height);
    let mut palette_model = palette::build_with_options(
        &region_map.regions,
        &lab,
        Some(alpha),
        options.max_colors,
        options.auto_colors,
    );
    drop(region_map);
    let mut indices = unmix::assign_indices(
        &lab,
        rgb_bytes,
        &grad_map,
        alpha,
        &palette_model,
        width,
        height,
    );
    let prev_palette_lab = palette_model.lab.clone();
    guided::reestimate_interior_palette(
        &mut palette_model,
        &lab,
        &grad_map.kinds,
        &indices,
        width,
        height,
    );
    if palette_model.lab != prev_palette_lab {
        indices = unmix::assign_indices(
            &lab,
            rgb_bytes,
            &grad_map,
            alpha,
            &palette_model,
            width,
            height,
        );
    }
    let spatial =
        crate::profile::compute_spatial_telemetry(&lab, rgb_bytes, alpha, &grad_map, width, height);
    let upscale_factor = crate::profile::detect_integer_upscale(rgb_bytes, width, height);
    if !crate::profile::is_small_typography_or_pixel_art(
        rgb_bytes,
        alpha,
        &grad_map,
        spatial,
        upscale_factor,
        jpeg_noise_score,
        palette_model.rgb.len(),
        width,
        height,
    ) {
        let _edge_coverage = crate::aa_ridge_unmix::absorb_monotonic_aa_ramps(
            &lab,
            &palette_model.lab,
            &ridge_mask,
            alpha,
            &mut indices,
            width,
            height,
        );
    }
    grad_map.normals = Vec::new();
    grad_map.magnitudes = Vec::new();
    if options.auto_colors {
        halo::prune_collinear_halos(
            &mut palette_model,
            &lab,
            rgb_bytes,
            &mut indices,
            width,
            height,
        );
        halo_sliver::prune_fragmented_near_duplicates(
            &mut palette_model,
            &lab,
            rgb_bytes,
            &mut indices,
            width,
            height,
            jpeg_noise_score,
        );
    }
    refine::icm_cleanup(
        &lab,
        &palette_model.lab,
        &grad_map,
        &mut indices,
        width,
        height,
        jpeg_noise_score,
    );

    let (diagnostics, auto_tuning) = analyze::analyze_and_tune(
        rgb_bytes,
        alpha,
        &grad_map,
        spatial,
        upscale_factor,
        jpeg_noise_score,
        palette_model.rgb.len(),
        width,
        height,
    );
    let raster = IndexedRaster::new(width, height, palette_model.rgb, indices)
        .ok_or(ColorError::InvalidBufferSize)?;
    Ok((raster, diagnostics, auto_tuning))
}
