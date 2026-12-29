//! Conditional chroma deblocking and edge-preserving joint bilateral filter in Oklab.

use kurva_types::{ImageDiagnostics, Oklab};

use crate::colorspace::WorkingBuffer;
use crate::config::DenoisePolicy;

/// Decide whether denoising should execute and apply it in-place when warranted.
///
/// Clean PNGs with low blockiness and ringing are bypassed completely under
/// `DenoisePolicy::Auto` so crisp edges stay untouched.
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
    if diag.jpeg_block_score >= 1.12 || policy == DenoisePolicy::Strong {
        deblock_chroma_8x8(buf, strength);
    }
    bilateral_oklab(buf, stroke_mask, strength);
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

/// Smooth chroma (`a`, `b`) gently across 8x8 JPEG block boundaries when luminance agrees.
fn deblock_chroma_8x8(buf: &mut WorkingBuffer, strength: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let alpha = (0.35 * strength).clamp(0.0, 0.48);
    let luma_thresh = 0.09 + 0.04 * strength;

    for y in 0..h {
        let row = y * w;
        let mut x = 8usize;
        while x < w {
            let p = row + x - 1;
            let q = row + x;
            blend_chroma_pair(buf, p, q, alpha, luma_thresh);
            x += 8;
        }
    }

    let mut y = 8usize;
    while y < h {
        let row_prev = (y - 1) * w;
        let row_cur = y * w;
        for x in 0..w {
            blend_chroma_pair(buf, row_prev + x, row_cur + x, alpha, luma_thresh);
        }
        y += 8;
    }
}

#[inline]
fn blend_chroma_pair(buf: &mut WorkingBuffer, p: usize, q: usize, alpha: f32, luma_thresh: f32) {
    if buf.alpha[p] < 128 || buf.alpha[q] < 128 {
        return;
    }
    let cp = buf.oklab[p];
    let cq = buf.oklab[q];
    if (cp.l - cq.l).abs() > luma_thresh {
        return;
    }
    let da = cq.a - cp.a;
    let db = cq.b - cp.b;
    buf.oklab[p] = Oklab::new(cp.l, cp.a + da * alpha, cp.b + db * alpha);
    buf.oklab[q] = Oklab::new(cq.l, cq.a - da * alpha, cq.b - db * alpha);
}

/// Edge-preserving joint bilateral filter in Oklab (stronger on chroma, guards thin strokes).
fn bilateral_oklab(buf: &mut WorkingBuffer, stroke_mask: &[bool], strength: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return;
    }

    let sigma_l = 0.045 + 0.030 * strength;
    let sigma_c = 0.085 + 0.055 * strength;
    let inv_2l2 = 1.0 / (2.0 * sigma_l * sigma_l);
    let inv_2c2 = 1.0 / (2.0 * sigma_c * sigma_c);
    let radius: isize = if strength >= 1.1 { 2 } else { 1 };
    let spatial_sigma = if radius == 2 { 1.4f32 } else { 1.0f32 };
    let inv_2s2 = 1.0 / (2.0 * spatial_sigma * spatial_sigma);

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
            let dl = nb.l - center.l;
            let da = nb.a - center.a;
            let db = nb.b - center.b;
            let dist_sq = dl * dl + da * da + db * db;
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
