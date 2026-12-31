//! Multi-tier adaptive JPEG preprocessing orchestrator in YCbCr/sRGB (no Oklab).
//!
//! - Tier 0 (Clean PNG): full bypass (`denoise_applied = false`).
//! - Tier 1 (Moderate JPEG): directional 8x8 loop deblocking + CfL guided filter.
//! - Tier 2 (Severe JPEG / Strong): deblocking + CfL + mode-aware L0/TV ringing suppression
//!   + LUT-accelerated edge-preserving bilateral polish in sRGB.

use kurva_types::ImageDiagnostics;

use crate::colorspace::{srgb_dist_sq, WorkingBuffer};
use crate::config::DenoisePolicy;
use crate::preprocess_cfl::apply_cfl_guided_filter;
use crate::preprocess_deblock::deblock_directional_8x8;
use crate::preprocess_tv::suppress_ringing_tv;

const BILAT_LUT_LEN: usize = 512;
const BILAT_SHIFT: u32 = 4;

/// Decide the adaptive preprocessing tier and apply it in-place when warranted.
pub fn apply_conditional_denoise(
    buf: &mut WorkingBuffer,
    diag: &mut ImageDiagnostics,
    stroke_mask: &[bool],
    policy: DenoisePolicy,
    bias: f32,
) {
    let strength = resolve_denoise_strength(diag, policy, bias);
    if strength <= 0.001 {
        diag.denoise_applied = false;
        return;
    }

    diag.denoise_applied = true;
    let is_severe = strength >= 0.72 || policy == DenoisePolicy::Strong;

    // Stage 1: H.264/HEVC-style directional 8x8 loop deblocking in YCbCr.
    deblock_directional_8x8(buf, stroke_mask, strength);

    // Stage 2: Chroma-from-Luma (CfL) guided filter + achromatic desaturation gate in YCbCr.
    let cfl_radius = if is_severe { 2 } else { 1 };
    let gray_thresh = if is_severe { 0.032 } else { 0.020 };
    apply_cfl_guided_filter(buf, cfl_radius, 0.0025, gray_thresh);

    // Stage 3: Mode-aware TV ringing suppression & LUT bilateral polish on severe JPEGs.
    if is_severe {
        suppress_ringing_tv(buf, stroke_mask, diag.resolved_mode, strength);
        let bilat_scale = if diag.resolved_mode == kurva_types::ColorMode::Photo {
            0.45
        } else {
            0.65
        };
        bilateral_srgb(buf, stroke_mask, strength * bilat_scale);
    }
}

/// Compute normalized denoising strength in `[0.0, 2.0]`.
fn resolve_denoise_strength(diag: &ImageDiagnostics, policy: DenoisePolicy, bias: f32) -> f32 {
    match policy {
        DenoisePolicy::Off => 0.0,
        DenoisePolicy::Light => 0.55 * bias,
        DenoisePolicy::Strong => 1.35 * bias,
        DenoisePolicy::Auto => {
            let block_excess = (diag.jpeg_block_score - 1.16).max(0.0);
            let ring_excess = (diag.ringing_score - 0.0020).max(0.0) * 140.0;
            let raw = block_excess * 1.6 + ring_excess;
            if raw < 0.08 {
                0.0
            } else {
                (raw * bias).clamp(0.30, 1.8)
            }
        }
    }
}

/// Edge-preserving bilateral polish in sRGB using a precomputed exponential range LUT.
fn bilateral_srgb(buf: &mut WorkingBuffer, stroke_mask: &[bool], strength: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return;
    }

    let sigma_srgb = 12.0 + 8.0 * strength;
    let inv_2s2 = 1.0 / (2.0 * sigma_srgb * sigma_srgb).max(1e-6);
    let mut range_lut = [0.0f32; BILAT_LUT_LEN];
    for (i, slot) in range_lut.iter_mut().enumerate() {
        *slot = (-((i << BILAT_SHIFT) as f32) * inv_2s2).exp();
    }

    let src = buf.srgb.clone();
    let mut dst = src.clone();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if buf.alpha[idx] == 0 || stroke_mask[idx] {
                continue;
            }
            dst[idx] = filter_pixel_srgb(x, y, w, h, &src, &buf.alpha, &range_lut);
        }
    }

    buf.srgb = dst;
}

#[inline]
fn filter_pixel_srgb(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    src: &[[u8; 3]],
    alpha: &[u8],
    range_lut: &[f32; BILAT_LUT_LEN],
) -> [u8; 3] {
    let center = src[y * w + x];
    let center_a = alpha[y * w + x] as f32;
    let mut sum_r = 0.0f32;
    let mut sum_g = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut sum_w = 0.0f32;

    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);

    for ny in y0..=y1 {
        let dy = ny as isize - y as isize;
        let row = ny * w;
        for nx in x0..=x1 {
            let nidx = row + nx;
            let na = alpha[nidx] as f32;
            if na <= 0.0 {
                continue;
            }
            let nb = src[nidx];
            let d2 = srgb_dist_sq(center, nb);
            let bucket = (d2 >> BILAT_SHIFT) as usize;
            if bucket >= BILAT_LUT_LEN {
                continue;
            }
            let dx = nx as isize - x as isize;
            let ws = match dx * dx + dy * dy {
                0 => 1.0f32,
                1 => 0.6065f32, // exp(-0.5)
                _ => 0.3679f32, // exp(-1.0)
            };
            let alpha_w = (255.0 - (na - center_a).abs()).max(0.0) * na * (1.0 / 65025.0);
            let wt = ws * alpha_w * range_lut[bucket];

            sum_r += nb[0] as f32 * wt;
            sum_g += nb[1] as f32 * wt;
            sum_b += nb[2] as f32 * wt;
            sum_w += wt;
        }
    }

    if sum_w <= 1e-6 {
        return center;
    }
    let inv = 1.0 / sum_w;
    [
        (sum_r * inv).clamp(0.0, 255.0).round() as u8,
        (sum_g * inv).clamp(0.0, 255.0).round() as u8,
        (sum_b * inv).clamp(0.0, 255.0).round() as u8,
    ]
}
