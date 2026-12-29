//! Mode-aware L0/TV-like edge-preserving ringing suppression in Oklab.

use kurva_types::{ColorMode, Oklab};

use crate::colorspace::WorkingBuffer;

/// Suppress Gibbs ringing and mosquito noise by iteratively flattening small Oklab gradients
/// while locking strong step edges and protected thin strokes.
///
/// - `Logo` / `LogoAa`: stronger flattening turning ringing into mirror-smooth plateaus.
/// - `Photo`: conservative chroma-weighted flattening preserving natural gradients and texture.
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

    let (iters, sigma_l, sigma_c, lambda_l, lambda_c) = match mode {
        ColorMode::Photo => (
            2usize,
            0.032 + 0.015 * strength,
            0.068 + 0.032 * strength,
            (0.18 * strength).clamp(0.08, 0.30),
            (0.32 * strength).clamp(0.15, 0.48),
        ),
        _ => (
            if strength >= 1.1 { 3usize } else { 2usize },
            0.048 + 0.025 * strength,
            0.095 + 0.045 * strength,
            (0.34 * strength).clamp(0.15, 0.48),
            (0.46 * strength).clamp(0.22, 0.58),
        ),
    };

    let inv_2l2 = 1.0 / (2.0 * sigma_l * sigma_l);
    let inv_2c2 = 1.0 / (2.0 * sigma_c * sigma_c);
    let mut dst = buf.oklab.clone();

    for _ in 0..iters {
        let src = &buf.oklab;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if buf.alpha[idx] == 0 || stroke_mask[idx] {
                    dst[idx] = src[idx];
                    continue;
                }
                dst[idx] = tv_step_pixel(
                    x, y, w, h, src, &buf.alpha, inv_2l2, inv_2c2, lambda_l, lambda_c,
                );
            }
        }
        buf.oklab.copy_from_slice(&dst);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tv_step_pixel(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    src: &[Oklab],
    alpha: &[u8],
    inv_2l2: f32,
    inv_2c2: f32,
    lambda_l: f32,
    lambda_c: f32,
) -> Oklab {
    let idx = y * w + x;
    let c = src[idx];
    let ca = alpha[idx] as f32 / 255.0;
    let mut sum_l = 0.0f32;
    let mut sum_a = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut wl_tot = 0.0f32;
    let mut wc_tot = 0.0f32;

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    for (dx, dy) in dirs {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
            continue;
        }
        let nidx = ny as usize * w + nx as usize;
        let na = alpha[nidx] as f32 / 255.0;
        if na <= 0.0 {
            continue;
        }
        let nb = src[nidx];
        let d2 = c.dist_sq(nb);
        let alpha_w = (1.0 - (na - ca).abs()).max(0.0);
        let wl = alpha_w * (-d2 * inv_2l2).exp();
        let wc = alpha_w * (-d2 * inv_2c2).exp();

        sum_l += (nb.l - c.l) * wl;
        wl_tot += wl;
        sum_a += (nb.a - c.a) * wc;
        sum_b += (nb.b - c.b) * wc;
        wc_tot += wc;
    }

    let nl = if wl_tot > 1e-6 {
        (c.l + lambda_l * (sum_l / wl_tot)).clamp(0.0, 1.0)
    } else {
        c.l
    };
    let (na, nb) = if wc_tot > 1e-6 {
        (
            c.a + lambda_c * (sum_a / wc_tot),
            c.b + lambda_c * (sum_b / wc_tot),
        )
    } else {
        (c.a, c.b)
    };
    Oklab::new(nl, na, nb)
}
