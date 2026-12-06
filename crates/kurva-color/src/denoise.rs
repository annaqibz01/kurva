//! Conditional JPEG blockiness/ringing estimation and edge-preserving Oklab smoothing.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

/// Minimum JPEG noise score required to trigger pre-filtering.
const JPEG_NOISE_TRIGGER: f32 = 0.00055;

/// Squared Oklab edge jump above which a pixel is never smoothed.
const EDGE_PRESERVE_SQ: f32 = 0.010;

/// Spatial and photometric Gaussian parameters for the 3x3 bilateral pass.
const TWO_SIGMA_S_SQ: f32 = 2.0 * 1.15 * 1.15;
const TWO_SIGMA_R_SQ: f32 = 2.0 * 0.040 * 0.040;

/// Pixel count threshold above which denoising runs across worker threads.
const PARALLEL_PIXEL_THRESHOLD: usize = 262_144;

/// Estimates 8x8 DCT block-boundary discontinuity and mild ringing noise in Oklab space.
///
/// Returns a deterministic non-negative score; crisp flat or smooth-gradient PNGs score
/// near `0.0`, while compressed JPEGs exhibit elevated 8-pixel grid steps or non-monotonic
/// ringing ripples near edges.
pub fn estimate_jpeg_noise(lab: &[[f32; 3]], alpha: &AlphaMap, width: usize, height: usize) -> f32 {
    if width < 16 || height < 16 {
        return 0.0;
    }

    let mut h_block_sum = 0.0_f64;
    let mut h_block_cnt = 0_usize;
    let mut h_inner_sum = 0.0_f64;
    let mut h_inner_cnt = 0_usize;

    let mut v_block_sum = 0.0_f64;
    let mut v_block_cnt = 0_usize;
    let mut v_inner_sum = 0.0_f64;
    let mut v_inner_cnt = 0_usize;

    let mut osc_cnt = 0_usize;
    let mut osc_tot = 0_usize;

    let row_step = if height >= 512 { 2 } else { 1 };
    for y in (1..(height - 1)).step_by(row_step) {
        let row = y * width;
        for x in 1..(width - 1) {
            let idx = row + x;
            if alpha.states[idx] != AlphaState::Opaque {
                continue;
            }
            let c = lab[idx];
            if alpha.states[idx - 1] == AlphaState::Opaque {
                let d2 = dist_sq_oklab(c, lab[idx - 1]);
                if (1.0e-6..=0.008).contains(&d2) {
                    if x % 8 == 0 {
                        h_block_sum += f64::from(d2);
                        h_block_cnt += 1;
                    } else {
                        h_inner_sum += f64::from(d2);
                        h_inner_cnt += 1;
                    }
                }
            }
            if alpha.states[idx - width] == AlphaState::Opaque {
                let d2 = dist_sq_oklab(c, lab[idx - width]);
                if (1.0e-6..=0.008).contains(&d2) {
                    if y % 8 == 0 {
                        v_block_sum += f64::from(d2);
                        v_block_cnt += 1;
                    } else {
                        v_inner_sum += f64::from(d2);
                        v_inner_cnt += 1;
                    }
                }
            }
            if alpha.states[idx - 1] == AlphaState::Opaque
                && alpha.states[idx + 1] == AlphaState::Opaque
                && alpha.states[idx - width] == AlphaState::Opaque
                && alpha.states[idx + width] == AlphaState::Opaque
            {
                osc_tot += 1;
                if is_micro_oscillation(c, lab[idx - 1], lab[idx + 1])
                    || is_micro_oscillation(c, lab[idx - width], lab[idx + width])
                {
                    osc_cnt += 1;
                }
            }
        }
    }

    let excess_h = block_excess(h_block_sum, h_block_cnt, h_inner_sum, h_inner_cnt);
    let excess_v = block_excess(v_block_sum, v_block_cnt, v_inner_sum, v_inner_cnt);
    let (excess, inner_mean) = if excess_h >= excess_v {
        excess_h
    } else {
        excess_v
    };

    let block_score = if excess >= 0.00025 {
        excess + inner_mean * 0.25
    } else {
        0.0
    };

    let ringing_score = if osc_tot >= 64 && osc_cnt >= 32 {
        let osc_frac = osc_cnt as f32 / osc_tot as f32;
        if osc_frac >= 0.035 {
            osc_frac * 0.006
        } else {
            0.0
        }
    } else {
        0.0
    };

    block_score.max(ringing_score)
}

#[inline]
fn block_excess(block_sum: f64, block_cnt: usize, inner_sum: f64, inner_cnt: usize) -> (f32, f32) {
    if block_cnt < 20 {
        return (0.0, 0.0);
    }
    let block_mean = (block_sum / block_cnt as f64) as f32;
    let inner_mean = if inner_cnt > 0 {
        (inner_sum / inner_cnt as f64) as f32
    } else {
        0.0
    };
    ((block_mean - inner_mean).max(0.0), inner_mean)
}

#[inline]
fn is_micro_oscillation(c: [f32; 3], prev: [f32; 3], next: [f32; 3]) -> bool {
    let dp = [prev[0] - c[0], prev[1] - c[1], prev[2] - c[2]];
    let dn = [next[0] - c[0], next[1] - c[1], next[2] - c[2]];
    let dot = dp[0] * dn[0] + dp[1] * dn[1] + dp[2] * dn[2];
    if dot <= 0.0 {
        return false;
    }
    let dp2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
    let dn2 = dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2];
    (1.5e-5..=0.006).contains(&dp2) && (1.5e-5..=0.006).contains(&dn2)
}

/// Applies a 2-pass edge-preserving Oklab bilateral filter when JPEG artifacts are detected.
///
/// Returns `(smoothed_lab, jpeg_noise_score)`. Clean PNGs bypass filtering untouched.
pub fn maybe_denoise<'a>(
    lab: &'a [[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> (std::borrow::Cow<'a, [[f32; 3]]>, f32) {
    let score = estimate_jpeg_noise(lab, alpha, width, height);
    if score < JPEG_NOISE_TRIGGER || width < 3 || height < 3 {
        return (std::borrow::Cow::Borrowed(lab), score);
    }

    let mut pass1 = lab.to_vec();
    run_bilateral_pass(lab, alpha, width, height, &mut pass1);
    let mut pass2 = pass1.clone();
    run_bilateral_pass(&pass1, alpha, width, height, &mut pass2);
    (std::borrow::Cow::Owned(pass2), score)
}

fn run_bilateral_pass(
    src: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    out: &mut [[f32; 3]],
) {
    let total = width * height;
    let threads = if total >= PARALLEL_PIXEL_THRESHOLD && height > 1 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    if threads <= 1 {
        denoise_rows(src, alpha, width, height, 0, height, out);
    } else {
        let rows = height.div_ceil(threads);
        std::thread::scope(|scope| {
            for (ci, chunk) in out.chunks_mut(rows * width).enumerate() {
                let y0 = ci * rows;
                let y1 = (y0 + chunk.len() / width).min(height);
                scope.spawn(move || {
                    denoise_rows(src, alpha, width, height, y0, y1, chunk);
                });
            }
        });
    }
}

static RANGE_LUT: std::sync::LazyLock<[f32; 257]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let frac = i as f32 / 256.0;
        let d_r2 = frac * EDGE_PRESERVE_SQ;
        (-d_r2 / TWO_SIGMA_R_SQ).exp()
    })
});

#[inline]
fn range_weight(d_r2: f32, lut: &[f32; 257]) -> f32 {
    let scaled = (d_r2 / EDGE_PRESERVE_SQ) * 256.0;
    let idx = (scaled as usize).min(255);
    let t = scaled - idx as f32;
    let a = lut[idx];
    a + t * (lut[idx + 1] - a)
}

fn denoise_rows(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    y_start: usize,
    y_end: usize,
    out: &mut [[f32; 3]],
) {
    let lut = &*RANGE_LUT;
    let w_card = (-1.0_f32 / TWO_SIGMA_S_SQ).exp();
    let w_diag = (-2.0_f32 / TWO_SIGMA_S_SQ).exp();
    for y in y_start..y_end {
        let out_row = &mut out[(y - y_start) * width..(y - y_start + 1) * width];
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        for (x, slot) in out_row.iter_mut().enumerate().take(width) {
            let idx = y * width + x;
            if alpha.states[idx] != AlphaState::Opaque {
                continue;
            }
            let c = lab[idx];
            if has_strong_local_contrast(lab, x, y, width, height, c) {
                continue;
            }

            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);

            let mut w_sum = 0.0_f32;
            let mut acc = [0.0_f32; 3];
            for ny in y0..=y1 {
                let dy_nz = usize::from(ny != y);
                for nx in x0..=x1 {
                    let n_idx = ny * width + nx;
                    if alpha.states[n_idx] != AlphaState::Opaque {
                        continue;
                    }
                    let n = lab[n_idx];
                    let d_r2 = dist_sq_oklab(c, n);
                    if d_r2 > EDGE_PRESERVE_SQ {
                        continue;
                    }
                    let spatial = match dy_nz + usize::from(nx != x) {
                        0 => 1.0_f32,
                        1 => w_card,
                        _ => w_diag,
                    };
                    let w = spatial * range_weight(d_r2, lut);
                    acc[0] += w * n[0];
                    acc[1] += w * n[1];
                    acc[2] += w * n[2];
                    w_sum += w;
                }
            }
            if w_sum > 1e-6 {
                let inv = 1.0 / w_sum;
                *slot = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        }
    }
}

fn has_strong_local_contrast(
    lab: &[[f32; 3]],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    c: [f32; 3],
) -> bool {
    let neighbors = [
        x.checked_sub(1).map(|nx| y * width + nx),
        (x + 1 < width).then(|| y * width + x + 1),
        y.checked_sub(1).map(|ny| ny * width + x),
        (y + 1 < height).then(|| (y + 1) * width + x),
    ];
    let mut high_sides = 0_usize;
    for n_idx in neighbors.into_iter().flatten() {
        if dist_sq_oklab(c, lab[n_idx]) > EDGE_PRESERVE_SQ {
            high_sides += 1;
        }
    }
    // Protect thin 1-px strokes surrounded on multiple sides by strong contrast.
    high_sides >= 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alpha::AlphaMap;

    #[test]
    fn clean_flat_canvas_scores_zero_and_skips_denoising() {
        let (w, h) = (24, 24);
        let lab = vec![[0.8, 0.01, -0.02]; w * h];
        let alpha = AlphaMap::all_opaque(w * h);
        let (out, score) = maybe_denoise(&lab, &alpha, w, h);
        assert!(score < 1e-6);
        assert_eq!(out, lab);
    }

    #[test]
    fn noisy_8x8_blocks_trigger_smoothing_without_blurring_sharp_stroke() {
        let (w, h) = (24, 24);
        let mut lab = vec![[0.9, 0.0, 0.0]; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x / 8) % 2 == 1 {
                    lab[y * w + x][0] = 0.85;
                }
                if x == 12 && (4..20).contains(&y) {
                    lab[y * w + x] = [0.1, 0.0, 0.0];
                }
            }
        }
        let alpha = AlphaMap::all_opaque(w * h);
        let (out, score) = maybe_denoise(&lab, &alpha, w, h);
        assert!(
            score >= JPEG_NOISE_TRIGGER,
            "expected JPEG score trigger, got {score}"
        );
        assert!(
            out[12 * w + 12][0] < 0.15,
            "sharp 1-px stroke must remain dark"
        );
    }

    #[test]
    fn non_monotonic_edge_ringing_triggers_denoising() {
        let (w, h) = (24, 24);
        let mut lab = vec![[0.9, 0.0, 0.0]; w * h];
        for y in 0..h {
            for x in 0..w {
                // Checkerboard micro-ripples (dp2 = dn2 = 0.0004, uniform spacing so block_score == 0.0).
                if (x + y) % 2 == 1 {
                    lab[y * w + x][0] = 0.92;
                }
            }
        }
        let alpha = AlphaMap::all_opaque(w * h);
        let score = estimate_jpeg_noise(&lab, &alpha, w, h);
        assert!(
            score >= JPEG_NOISE_TRIGGER,
            "expected ringing score >= {JPEG_NOISE_TRIGGER}, got {score}"
        );
        let (_, used_score) = maybe_denoise(&lab, &alpha, w, h);
        assert!(used_score >= JPEG_NOISE_TRIGGER);
    }

    #[test]
    fn smooth_gradient_and_aa_ramp_score_zero() {
        let (w, h) = (24, 24);
        let mut lab = vec![[0.0, 0.0, 0.0]; w * h];
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                lab[y * w + x] = [0.2 + 0.6 * t, 0.01 * t, -0.01 * t];
            }
        }
        let alpha = AlphaMap::all_opaque(w * h);
        let score = estimate_jpeg_noise(&lab, &alpha, w, h);
        assert!(
            score < 1e-6,
            "smooth monotonic gradient must score near 0.0, got {score}"
        );
    }
}
