//! 7-profile scenario telemetry, integer upscale detection, and raster downsampling.

use crate::alpha::{AlphaMap, AlphaState};
use crate::gradient::GradientMap;
use kurva_types::{IndexedRaster, TRANSPARENT_INDEX};

/// Extra spatial telemetry used to disambiguate all 7 `ArtworkProfile` scenarios.
#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct SpatialTelemetry {
    pub smooth_grad_fraction: f32,
    pub thin_stroke_of_non_bg: f32,
    pub bg_fraction: f32,
    pub bg_uneven: bool,
    pub color_entropy: f32,
}

/// Detects an exact integer nearest-neighbor upscale factor `k in 2..=16`
/// where native dimensions `(width / k, height / k)` are `<= 192` and `>= 8`.
pub fn detect_integer_upscale(rgb_bytes: &[u8], width: usize, height: usize) -> Option<usize> {
    if width < 16 || height < 16 || rgb_bytes.len() < width * height * 3 {
        return None;
    }
    for k in (2..=16).rev() {
        if !width.is_multiple_of(k) || !height.is_multiple_of(k) {
            continue;
        }
        let nw = width / k;
        let nh = height / k;
        if nw < 8 || nh < 8 || nw > 192 || nh > 192 {
            continue;
        }
        if is_block_uniform(rgb_bytes, width, nw, nh, k) {
            return Some(k);
        }
    }
    None
}

fn is_block_uniform(rgb: &[u8], width: usize, nw: usize, nh: usize, k: usize) -> bool {
    let total_blocks = nw * nh;
    let max_mismatches = (total_blocks / 200).max(1);
    let mut mismatches = 0usize;
    let mut step_edges = 0usize;
    let mut ramp_edges = 0usize;

    for by in 0..nh {
        let y0 = by * k;
        for bx in 0..nw {
            let x0 = bx * k;
            let ref_idx = (y0 * width + x0) * 3;
            let (r0, g0, b0) = (rgb[ref_idx], rgb[ref_idx + 1], rgb[ref_idx + 2]);
            let mut block_ok = true;
            for dy in 0..k {
                let row = (y0 + dy) * width + x0;
                for dx in 0..k {
                    let idx = (row + dx) * 3;
                    if rgb[idx] != r0 || rgb[idx + 1] != g0 || rgb[idx + 2] != b0 {
                        block_ok = false;
                        break;
                    }
                }
                if !block_ok {
                    break;
                }
            }
            if !block_ok {
                mismatches += 1;
                if mismatches > max_mismatches {
                    return false;
                }
            }
            if bx + 1 < nw {
                let n_idx = (y0 * width + x0 + k) * 3;
                let d = rgb[n_idx]
                    .abs_diff(r0)
                    .max(rgb[n_idx + 1].abs_diff(g0))
                    .max(rgb[n_idx + 2].abs_diff(b0));
                if d >= 4 {
                    step_edges += 1;
                } else if d > 0 {
                    ramp_edges += 1;
                }
            }
        }
    }
    step_edges > ramp_edges
}

/// Downsamples an `IndexedRaster` by integer `factor` using block center/mode selection.
pub fn downsample_indexed_raster(raster: &IndexedRaster, factor: usize) -> IndexedRaster {
    if factor <= 1 || !raster.width.is_multiple_of(factor) || !raster.height.is_multiple_of(factor)
    {
        return raster.clone();
    }
    let nw = raster.width / factor;
    let nh = raster.height / factor;
    let mut indices = Vec::with_capacity(nw * nh);
    let mid = factor / 2;

    for by in 0..nh {
        let y = by * factor + mid;
        for bx in 0..nw {
            let x = bx * factor + mid;
            let center = raster.indices[y * raster.width + x];
            if center != TRANSPARENT_INDEX {
                indices.push(center);
                continue;
            }
            let mut chosen = center;
            for dy in 0..factor {
                for dx in 0..factor {
                    let v = raster.indices[(by * factor + dy) * raster.width + (bx * factor + dx)];
                    if v != TRANSPARENT_INDEX {
                        chosen = v;
                        break;
                    }
                }
                if chosen != TRANSPARENT_INDEX {
                    break;
                }
            }
            indices.push(chosen);
        }
    }

    IndexedRaster::new(nw, nh, raster.palette.clone(), indices).unwrap_or_else(|| raster.clone())
}

/// Computes gradient coherence, background uniformity, and color entropy in O(N).
pub(crate) fn compute_spatial_telemetry(
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    grad_map: &GradientMap,
    width: usize,
    height: usize,
) -> SpatialTelemetry {
    let total = width * height;
    if total == 0 || lab.len() != total || grad_map.magnitudes.len() != total {
        return SpatialTelemetry::default();
    }

    let mut opaque = 0usize;
    let mut smooth_grad = 0usize;
    let mut bright_count = 0usize;
    let mut bright_l_sum = 0.0_f64;
    let mut bright_l_sq = 0.0_f64;
    let mut hist = [0u32; 4096];

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            opaque += 1;
            let c = lab[idx];
            if c[0] >= 0.65 {
                bright_count += 1;
                let l = f64::from(c[0]);
                bright_l_sum += l;
                bright_l_sq += l * l;
            }
            let rgb_i = idx * 3;
            let bin = (((rgb_bytes[rgb_i] >> 4) as usize) << 8)
                | (((rgb_bytes[rgb_i + 1] >> 4) as usize) << 4)
                | ((rgb_bytes[rgb_i + 2] >> 4) as usize);
            hist[bin] += 1;

            if x > 0 && x + 1 < width && y > 0 && y + 1 < height {
                let mag = grad_map.magnitudes[idx];
                if (0.0008..=0.075).contains(&mag) {
                    let lap_l = (lab[idx - 1][0]
                        + lab[idx + 1][0]
                        + lab[idx - width][0]
                        + lab[idx + width][0]
                        - 4.0 * c[0])
                        .abs();
                    let lap_a = (lab[idx - 1][1]
                        + lab[idx + 1][1]
                        + lab[idx - width][1]
                        + lab[idx + width][1]
                        - 4.0 * c[1])
                        .abs();
                    let lap_b = (lab[idx - 1][2]
                        + lab[idx + 1][2]
                        + lab[idx - width][2]
                        + lab[idx + width][2]
                        - 4.0 * c[2])
                        .abs();
                    if lap_l + lap_a + lap_b <= 0.008 {
                        smooth_grad += 1;
                    }
                }
            }
        }
    }

    let denom = opaque.max(1) as f32;
    let bg_fraction = bright_count as f32 / denom;
    let bg_std = if bright_count > 16 {
        let mean = bright_l_sum / bright_count as f64;
        ((bright_l_sq / bright_count as f64) - mean * mean)
            .max(0.0)
            .sqrt()
    } else {
        0.0
    };
    let bg_uneven = bg_fraction >= 0.65 && bg_std >= 0.012;
    let non_bg_opaque = opaque.saturating_sub(bright_count).max(1);
    let thin_stroke_of_non_bg = grad_map.thin_stroke_count as f32 / non_bg_opaque as f32;

    let mut entropy = 0.0_f64;
    let inv_opaque = 1.0 / opaque.max(1) as f64;
    for &count in &hist {
        if count > 0 {
            let p = f64::from(count) * inv_opaque;
            entropy -= p * p.log2();
        }
    }
    let color_entropy = (entropy / 12.0).clamp(0.0, 1.0) as f32;

    SpatialTelemetry {
        smooth_grad_fraction: smooth_grad as f32 / denom,
        thin_stroke_of_non_bg,
        bg_fraction,
        bg_uneven,
        color_entropy,
    }
}

/// Returns `true` when sampled opaque pixels exhibit strong ink contrast (`delta_L > 0.35`)
/// combined with low overall Oklab chroma (`p90_chroma < 0.08`), typical of shaded monochrome emblems.
pub(crate) fn is_shaded_monochrome_emblem(
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> bool {
    if width < 4
        || height < 4
        || rgb_bytes.len() < width * height * 3
        || alpha.states.len() < width * height
    {
        return false;
    }
    let step_x = (width / 64).max(1);
    let step_y = (height / 64).max(1);
    let (mut l_min, mut l_max) = (1.0_f32, 0.0_f32);
    let mut chromas = Vec::with_capacity(4096);
    for y in (0..height).step_by(step_y) {
        for x in (0..width).step_by(step_x) {
            let idx = y * width + x;
            if alpha.states[idx] != AlphaState::Opaque {
                continue;
            }
            let p = idx * 3;
            let lab = crate::oklab::from_srgb(kurva_types::ColorRgb::new(
                rgb_bytes[p],
                rgb_bytes[p + 1],
                rgb_bytes[p + 2],
            ));
            if lab[0].is_finite() && lab[1].is_finite() && lab[2].is_finite() {
                l_min = l_min.min(lab[0]);
                l_max = l_max.max(lab[0]);
                chromas.push((lab[1] * lab[1] + lab[2] * lab[2]).sqrt());
            }
        }
    }
    if chromas.len() < 16 || (l_max - l_min) <= 0.35 {
        return false;
    }
    let p90_idx = (chromas.len() * 9) / 10;
    chromas.select_nth_unstable_by(p90_idx, |a, b| a.total_cmp(b));
    chromas[p90_idx] < 0.08
}

/// Returns `true` for `PixelArt` or `SmallTypography` rasters where sub-pixel
/// Oklab AA ramps must be preserved without plateau snapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn is_small_typography_or_pixel_art(
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    grad_map: &GradientMap,
    spatial: SpatialTelemetry,
    upscale_factor: Option<usize>,
    jpeg_noise_score: f32,
    palette_len: usize,
    width: usize,
    height: usize,
) -> bool {
    if upscale_factor.is_some() && jpeg_noise_score < 0.00055 && spatial.smooth_grad_fraction < 0.12
    {
        return true;
    }
    let total = (width * height).max(1);
    let opaque_total = total.saturating_sub(alpha.transparent_count).max(1);
    let (mut flat_opaque, mut trans_opaque) = (0_usize, 0_usize);
    for (&state, &kind) in alpha.states.iter().zip(grad_map.kinds.iter()) {
        if state == AlphaState::Transparent {
            continue;
        }
        match kind {
            crate::gradient::PixelKind::FlatInterior => flat_opaque += 1,
            crate::gradient::PixelKind::Transition => trans_opaque += 1,
        }
    }
    let flat_fraction = flat_opaque as f32 / opaque_total as f32;
    let trans_fraction = trans_opaque as f32 / opaque_total as f32;
    let thin_density = grad_map.thin_stroke_count as f32 / opaque_total as f32;
    if width <= 192
        && height <= 192
        && trans_fraction <= 0.025
        && flat_fraction >= 0.88
        && palette_len <= 16
    {
        return true;
    }
    if thin_density > 0.015
        || (thin_density > 0.004 && thin_density / trans_fraction.max(0.05) > 0.032)
    {
        return true;
    }
    matches!(
        crate::tiny_mlp_profile::predict_profile_hint(
            rgb_bytes,
            Some(&alpha.alphas),
            width,
            height,
        ),
        Some(crate::tiny_mlp_profile::ProfileHint::SmallTypography)
    )
}
