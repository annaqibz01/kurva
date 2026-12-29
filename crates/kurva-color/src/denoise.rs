//! Multi-tier adaptive JPEG preprocessing orchestrator in Oklab.
//!
//! - Tier 0 (Clean PNG): full bypass (`denoise_applied = false`).
//! - Tier 1 (Moderate JPEG): directional 8x8 loop deblocking + CfL guided filter.
//! - Tier 2 (Severe JPEG / Strong): deblocking + CfL + mode-aware L0/TV ringing suppression
//!   + light edge-preserving bilateral polish.

use kurva_types::{ImageDiagnostics, Oklab};

use crate::colorspace::WorkingBuffer;
use crate::config::DenoisePolicy;
use crate::preprocess_cfl::apply_cfl_guided_filter;
use crate::preprocess_deblock::deblock_directional_8x8;
use crate::preprocess_tv::suppress_ringing_tv;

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

    // Stage 1: H.264/HEVC-style directional 8x8 loop deblocking.
    deblock_directional_8x8(buf, stroke_mask, strength);

    // Stage 2: Chroma-from-Luma (CfL) guided filter + achromatic desaturation gate.
    let cfl_radius = if is_severe { 2 } else { 1 };
    let gray_thresh = if is_severe { 0.022 } else { 0.014 };
    apply_cfl_guided_filter(buf, cfl_radius, 0.0025, gray_thresh);

    // Stage 3: Mode-aware L0/TV-like ringing suppression & bilateral polish on severe JPEGs.
    if is_severe {
        suppress_ringing_tv(buf, stroke_mask, diag.resolved_mode, strength);
        bilateral_oklab(buf, stroke_mask, strength * 0.65);
    }

    buf.sync_linear_from_oklab();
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

/// Edge-preserving joint bilateral polish in Oklab (guards thin strokes and alpha edges).
fn bilateral_oklab(buf: &mut WorkingBuffer, stroke_mask: &[bool], strength: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return;
    }

    let sigma_l = 0.040 + 0.024 * strength;
    let sigma_c = 0.078 + 0.048 * strength;
    let inv_2l2 = 1.0 / (2.0 * sigma_l * sigma_l);
    let inv_2c2 = 1.0 / (2.0 * sigma_c * sigma_c);
    let radius: isize = 1;
    let inv_2s2 = 0.5f32;

    let src = buf.oklab.clone();
    let mut dst = src.clone();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if buf.alpha[idx] == 0 || stroke_mask[idx] {
                continue;
            }
            dst[idx] = filter_pixel(
                x, y, w, h, radius, &src, &buf.alpha, inv_2s2, inv_2l2, inv_2c2,
            );
        }
    }

    buf.oklab = dst;
}

#[allow(clippy::too_many_arguments)]
fn filter_pixel(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    radius: isize,
    src: &[Oklab],
    alpha: &[u8],
    inv_2s2: f32,
    inv_2l2: f32,
    inv_2c2: f32,
) -> Oklab {
    let center = src[y * w + x];
    let center_a = alpha[y * w + x] as f32 / 255.0;
    let mut sum_l = 0.0f32;
    let mut sum_a = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut w_l = 0.0f32;
    let mut w_c = 0.0f32;

    let y0 = (y as isize - radius).max(0) as usize;
    let y1 = (y as isize + radius).min(h as isize - 1) as usize;
    let x0 = (x as isize - radius).max(0) as usize;
    let x1 = (x as isize + radius).min(w as isize - 1) as usize;

    for ny in y0..=y1 {
        let dy = ny as isize - y as isize;
        let row = ny * w;
        for nx in x0..=x1 {
            let nidx = row + nx;
            let na = alpha[nidx] as f32 / 255.0;
            if na <= 0.0 {
                continue;
            }
            let dx = nx as isize - x as isize;
            let ws = (-((dx * dx + dy * dy) as f32) * inv_2s2).exp();
            let nb = src[nidx];
            let dist_sq = nb.dist_sq(center);
            let alpha_w = (1.0 - (na - center_a).abs()).max(0.0) * na;

            let wl = ws * alpha_w * (-dist_sq * inv_2l2).exp();
            let wc = ws * alpha_w * (-dist_sq * inv_2c2).exp();

            sum_l += nb.l * wl;
            w_l += wl;
            sum_a += nb.a * wc;
            sum_b += nb.b * wc;
            w_c += wc;
        }
    }

    let l = if w_l > 1e-6 { sum_l / w_l } else { center.l };
    let a = if w_c > 1e-6 { sum_a / w_c } else { center.a };
    let b = if w_c > 1e-6 { sum_b / w_c } else { center.b };
    Oklab::new(l, a, b)
}
