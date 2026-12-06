//! Conditional JPEG blockiness/ringing estimation and edge-preserving Oklab smoothing.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

const JPEG_NOISE_TRIGGER: f32 = 0.00055;
const EDGE_PRESERVE_SQ: f32 = 0.010;
const TWO_SIGMA_S_SQ: f32 = 2.0 * 1.15 * 1.15;
const TWO_SIGMA_R_SQ: f32 = 2.0 * 0.040 * 0.040;

/// Estimates 8x8 DCT block-boundary discontinuity and mild ringing noise in Oklab space.
pub fn estimate_jpeg_noise(lab: &[[f32; 3]], alpha: &AlphaMap, width: usize, height: usize) -> f32 {
    if width < 16 || height < 16 {
        return 0.0;
    }
    let (mut h_blk_s, mut h_blk_c, mut h_in_s, mut h_in_c) = (0.0_f64, 0_usize, 0.0_f64, 0_usize);
    let (mut v_blk_s, mut v_blk_c, mut v_in_s, mut v_in_c) = (0.0_f64, 0_usize, 0.0_f64, 0_usize);
    let (mut osc_cnt, mut osc_tot) = (0_usize, 0_usize);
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
                        h_blk_s += f64::from(d2);
                        h_blk_c += 1;
                    } else {
                        h_in_s += f64::from(d2);
                        h_in_c += 1;
                    }
                }
            }
            if alpha.states[idx - width] == AlphaState::Opaque {
                let d2 = dist_sq_oklab(c, lab[idx - width]);
                if (1.0e-6..=0.008).contains(&d2) {
                    if y % 8 == 0 {
                        v_blk_s += f64::from(d2);
                        v_blk_c += 1;
                    } else {
                        v_in_s += f64::from(d2);
                        v_in_c += 1;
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
    let (h_ex, h_in) = block_excess(h_blk_s, h_blk_c, h_in_s, h_in_c);
    let (v_ex, v_in) = block_excess(v_blk_s, v_blk_c, v_in_s, v_in_c);
    let block_score = h_ex.max(v_ex);
    let ringing_score = if osc_tot >= 32 {
        let ratio = osc_cnt as f32 / osc_tot as f32;
        if ratio >= 0.08 {
            let amp = h_in.max(v_in).max(0.0006);
            amp * (ratio / 0.08).min(3.0)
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

/// Applies O(N) luminance-guided Oklab chroma filtering plus edge-preserving
/// luminance smoothing when JPEG or scan artifacts are detected.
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

    let mut l_pass1 = lab.to_vec();
    bilateral_luma_pass(lab, alpha, width, height, &mut l_pass1);
    let mut l_pass2 = l_pass1.clone();
    bilateral_luma_pass(&l_pass1, alpha, width, height, &mut l_pass2);
    let filtered = crate::guided::guided_chroma_filter(
        &l_pass2,
        alpha,
        width,
        height,
        2,
        crate::guided::DEFAULT_GUIDED_EPS,
    );
    (std::borrow::Cow::Owned(filtered), score)
}

fn bilateral_luma_pass(
    src: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    out: &mut [[f32; 3]],
) {
    let w_card = (-1.0_f32 / TWO_SIGMA_S_SQ).exp();
    let w_diag = (-2.0_f32 / TWO_SIGMA_S_SQ).exp();
    for y in 0..height {
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(height - 1));
        for x in 0..width {
            let idx = y * width + x;
            if alpha.states[idx] != AlphaState::Opaque {
                continue;
            }
            let c = src[idx];
            if has_strong_local_contrast(src, x, y, width, height, c) {
                continue;
            }
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(width - 1));
            let (mut w_sum, mut l_acc) = (0.0_f32, 0.0_f32);
            for ny in y0..=y1 {
                let dy = usize::from(ny != y);
                for nx in x0..=x1 {
                    let n_idx = ny * width + nx;
                    if alpha.states[n_idx] != AlphaState::Opaque {
                        continue;
                    }
                    let n = src[n_idx];
                    let d_r2 = dist_sq_oklab(c, n);
                    if d_r2 > EDGE_PRESERVE_SQ {
                        continue;
                    }
                    let spatial = match dy + usize::from(nx != x) {
                        0 => 1.0_f32,
                        1 => w_card,
                        _ => w_diag,
                    };
                    let w = spatial * (-d_r2 / TWO_SIGMA_R_SQ).exp();
                    l_acc += w * n[0];
                    w_sum += w;
                }
            }
            if w_sum > 1e-6 {
                out[idx][0] = l_acc / w_sum;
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
    let high_sides = neighbors
        .into_iter()
        .flatten()
        .filter(|&n_idx| dist_sq_oklab(c, lab[n_idx]) > EDGE_PRESERVE_SQ)
        .count();
    high_sides >= 2
}
