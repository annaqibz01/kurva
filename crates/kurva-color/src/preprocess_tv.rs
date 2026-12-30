//! Mode-aware L0/TV-like edge-preserving ringing suppression in sRGB using range LUTs.

use kurva_types::ColorMode;

use crate::colorspace::{srgb_dist_sq, WorkingBuffer};

const RANGE_LUT_LEN: usize = 512;
const RANGE_SHIFT: u32 = 4; // maps dist_sq in 0..8192 to 0..512 (sRGB dist up to ~90).

/// Suppress Gibbs ringing and mosquito noise by iteratively flattening small sRGB gradients
/// while locking strong step edges and protected thin strokes.
pub fn suppress_ringing_tv(
    buf: &mut WorkingBuffer,
    stroke_mask: &[bool],
    mode: ColorMode,
    strength: f32,
) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 || strength <= 0.001 {
        return;
    }

    let (iters, sigma_srgb, lambda) = match mode {
        ColorMode::Photo => (
            2usize,
            10.0 + 5.0 * strength,
            (0.22 * strength).clamp(0.08, 0.34),
        ),
        _ => (
            if strength >= 1.1 { 3usize } else { 2usize },
            14.0 + 7.0 * strength,
            (0.36 * strength).clamp(0.16, 0.50),
        ),
    };

    let range_lut = build_exp_lut(sigma_srgb);
    let mut dst = buf.srgb.clone();

    for _ in 0..iters {
        let src = &buf.srgb;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if buf.alpha[idx] == 0 || stroke_mask[idx] {
                    dst[idx] = src[idx];
                    continue;
                }
                dst[idx] = tv_step_pixel(x, y, w, h, src, &buf.alpha, &range_lut, lambda);
            }
        }
        buf.srgb.copy_from_slice(&dst);
    }
}

fn build_exp_lut(sigma_srgb: f32) -> [f32; RANGE_LUT_LEN] {
    let inv_2s2 = 1.0 / (2.0 * sigma_srgb * sigma_srgb).max(1e-6);
    let mut lut = [0.0f32; RANGE_LUT_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        let d2 = (i << RANGE_SHIFT) as f32;
        *slot = (-d2 * inv_2s2).exp();
    }
    lut
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tv_step_pixel(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    src: &[[u8; 3]],
    alpha: &[u8],
    range_lut: &[f32; RANGE_LUT_LEN],
    lambda: f32,
) -> [u8; 3] {
    let idx = y * w + x;
    let c = src[idx];
    let ca = alpha[idx] as f32;
    let mut sr = 0.0f32;
    let mut sg = 0.0f32;
    let mut sb = 0.0f32;
    let mut w_tot = 0.0f32;

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    for (dx, dy) in dirs {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
            continue;
        }
        let nidx = ny as usize * w + nx as usize;
        let na = alpha[nidx] as f32;
        if na <= 0.0 {
            continue;
        }
        let nb = src[nidx];
        let d2 = srgb_dist_sq(c, nb);
        let bucket = (d2 >> RANGE_SHIFT) as usize;
        if bucket >= RANGE_LUT_LEN {
            continue;
        }
        let alpha_w = (255.0 - (na - ca).abs()).max(0.0) * (1.0 / 255.0);
        let wt = alpha_w * range_lut[bucket];
        sr += (nb[0] as f32 - c[0] as f32) * wt;
        sg += (nb[1] as f32 - c[1] as f32) * wt;
        sb += (nb[2] as f32 - c[2] as f32) * wt;
        w_tot += wt;
    }

    if w_tot <= 1e-6 {
        return c;
    }
    let scale = lambda / w_tot;
    [
        (c[0] as f32 + sr * scale).clamp(0.0, 255.0).round() as u8,
        (c[1] as f32 + sg * scale).clamp(0.0, 255.0).round() as u8,
        (c[2] as f32 + sb * scale).clamp(0.0, 255.0).round() as u8,
    ]
}
