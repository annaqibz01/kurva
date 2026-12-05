//! Conditional JPEG blockiness/ringing estimation and edge-preserving Oklab smoothing.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

/// Minimum JPEG noise score required to trigger pre-filtering.
const JPEG_NOISE_TRIGGER: f32 = 0.00055;

/// Squared Oklab edge jump above which a pixel is never smoothed.
const EDGE_PRESERVE_SQ: f32 = 0.016;

/// Spatial and photometric Gaussian parameters for the 3x3 bilateral pass.
const TWO_SIGMA_S_SQ: f32 = 2.0 * 1.15 * 1.15;
const TWO_SIGMA_R_SQ: f32 = 2.0 * 0.045 * 0.045;

/// Estimates 8x8 DCT block-boundary discontinuity and mild ringing noise in Oklab space.
///
/// Returns a deterministic non-negative score; crisp flat PNGs score near `0.0`, while
/// compressed JPEGs exhibit elevated micro-steps across 8-pixel boundaries and near edges.
pub fn estimate_jpeg_noise(lab: &[[f32; 3]], alpha: &AlphaMap, width: usize, height: usize) -> f32 {
    if width < 16 || height < 16 {
        return 0.0;
    }

    let mut block_sum = 0.0_f64;
    let mut block_cnt = 0_usize;
    let mut inner_sum = 0.0_f64;
    let mut inner_cnt = 0_usize;

    let row_step = if height >= 512 { 2 } else { 1 };
    for y in (1..(height - 1)).step_by(row_step) {
        let row = y * width;
        for x in 1..(width - 1) {
            let idx = row + x;
            if alpha.states[idx] != AlphaState::Opaque
                || alpha.states[idx - 1] != AlphaState::Opaque
            {
                continue;
            }
            let d2 = dist_sq_oklab(lab[idx], lab[idx - 1]);
            // Ignore identical flat pixels and genuine artwork edges; focus on quantization ripples.
            if !(1.0e-6..=0.008).contains(&d2) {
                continue;
            }
            if x % 8 == 0 {
                block_sum += f64::from(d2);
                block_cnt += 1;
            } else {
                inner_sum += f64::from(d2);
                inner_cnt += 1;
            }
        }
    }

    if block_cnt < 20 {
        return 0.0;
    }
    let block_mean = (block_sum / block_cnt as f64) as f32;
    let inner_mean = if inner_cnt > 0 {
        (inner_sum / inner_cnt as f64) as f32
    } else {
        0.0
    };
    let excess = (block_mean - inner_mean).max(0.0);
    if excess < 0.00025 {
        return 0.0;
    }
    excess + inner_mean * 0.25
}

/// Applies an edge-preserving Oklab bilateral pass when JPEG artifacts are detected.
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

    let mut out = lab.to_vec();
    for y in 0..height {
        for x in 0..width {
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
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(height - 1);

            let mut w_sum = 0.0_f32;
            let mut acc = [0.0_f32; 3];
            for ny in y0..=y1 {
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
                    let dx = (nx as isize - x as isize) as f32;
                    let dy = (ny as isize - y as isize) as f32;
                    let d_s2 = dx * dx + dy * dy;
                    let w = (-d_s2 / TWO_SIGMA_S_SQ - d_r2 / TWO_SIGMA_R_SQ).exp();
                    acc[0] += w * n[0];
                    acc[1] += w * n[1];
                    acc[2] += w * n[2];
                    w_sum += w;
                }
            }
            if w_sum > 1e-6 {
                let inv = 1.0 / w_sum;
                out[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        }
    }
    (std::borrow::Cow::Owned(out), score)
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
}
