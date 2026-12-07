//! Deterministic 64-feature perceptual Oklab, JPEG/chroma-bleed, gradient-ramp,
//! thin-stroke, and matte/halo diagnostic extractor for the `KMLP` Profile model.

use crate::kmlp_loader::fnv1a_64_feature_names;
use crate::oklab_soa::OklabSoaBuffer;
use crate::profile_features_diag::{border_uniformity, clamp01, small_component_stats};
use crate::profile_features_grad::fill_gradient_and_halo;
use crate::profile_features_pass::fill_quantiles_and_grid;

#[rustfmt::skip]
pub const PROFILE_FEATURE_NAMES: [&str; 64] = [
    "oklab_unique_bins_4", "oklab_unique_bins_8", "oklab_unique_bins_16", "oklab_unique_bins_32",
    "l_p10", "l_p25", "l_p50", "l_p75", "l_p90",
    "a_p10", "a_p25", "a_p50", "a_p75", "a_p90",
    "b_p10", "b_p25", "b_p50", "b_p75", "b_p90",
    "flat_region_ratio",
    "jpeg_max_x_block_ratio", "jpeg_max_y_block_ratio", "jpeg_aligned_0_0_ratio", "jpeg_max_nonaligned_ratio",
    "jpeg_phase_contrast", "chroma_420_x_flat_frac", "chroma_420_y_flat_frac", "chroma_to_luma_edge_ratio",
    "chroma_bleeding_halo_score", "subblock_4x4_grid_ratio", "dct_ringing_osc_rate", "flat_laplacian_energy",
    "jpeg_chroma_block_ratio", "upscale_2x_repeat_score", "upscale_3x_repeat_score", "upscale_4x_repeat_score",
    "grad_hist_0", "grad_hist_1", "grad_hist_2", "grad_hist_3",
    "grad_hist_4", "grad_hist_5", "grad_hist_6", "grad_hist_7",
    "smooth_gradient_fraction", "ramp_linearity_score", "gradient_coherence", "thin_stroke_1px_density",
    "thin_stroke_2px_density", "edge_pixel_density", "sharp_step_edge_fraction", "dominant_orientation_anisotropy",
    "semi_transparent_ratio", "transparent_ratio", "aa_fringe_rgb_ratio", "dark_matte_halo_corr",
    "white_matte_halo_corr", "small_cc_count_norm", "small_cc_area_mean", "small_cc_aspect_mean",
    "cc_fill_ratio_mean", "border_bg_uniformity", "log_min_dim", "aspect_ratio_log",
];

pub const PROFILE_SCHEMA_HASH: u64 = fnv1a_64_feature_names(&PROFILE_FEATURE_NAMES);

/// Extract 64 normalized `[0.0, 1.0]` image-level diagnostic features.
pub fn extract_profile_64(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> [f32; 64] {
    let mut feat = [0.0f32; 64];
    let Some(px_count) = width.checked_mul(height) else {
        return feat;
    };
    if width < 3 || height < 3 || rgb_bytes.len() < px_count * 3 {
        return feat;
    }
    let Some(soa) = OklabSoaBuffer::from_rgb_bytes(&rgb_bytes[..px_count * 3], width, height)
    else {
        return feat;
    };

    fill_quantiles_and_grid(&soa, &mut feat);
    fill_gradient_and_halo(&soa, &mut feat);

    if let Some(a_buf) = alpha {
        let semi = a_buf
            .iter()
            .take(px_count)
            .filter(|&&a| a > 0 && a < 255)
            .count();
        let trans = a_buf.iter().take(px_count).filter(|&&a| a == 0).count();
        feat[52] = clamp01((semi as f32 / px_count as f32) * 4.0);
        feat[53] = clamp01(trans as f32 / px_count as f32);
    }
    let cc = small_component_stats(&soa);
    feat[57..61].copy_from_slice(&cc);
    feat[61] = clamp01(border_uniformity(&soa));
    feat[62] = clamp01((width.min(height) as f32).max(1.0).log2() / 12.0);
    feat[63] = clamp01((width as f32 / height.max(1) as f32).ln().abs() / 3.0);
    feat
}
