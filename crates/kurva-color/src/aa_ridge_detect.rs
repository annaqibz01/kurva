//! Morphological 1-2 px ridge detection on denoised Oklab luminance.

use crate::alpha::{AlphaMap, AlphaState};

const TOP_BOTTOM_HAT_THRESH: f32 = 0.18;
const FLANK_CONTRAST_MIN: f32 = 0.15;

/// Detects thin 1-2 px dark/light ink ridges and fine hatching lines using
/// Oklab luminance (`L`) 5x5 morphological Top-Hat and Bottom-Hat filtering,
/// pruning isolated 1-px speckles that lack an 8-connected ridge neighbor.
pub(crate) fn detect_morphological_ridges(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> Vec<bool> {
    let n = width.saturating_mul(height);
    if width < 5 || height < 5 || lab.len() != n || alpha.states.len() != n {
        return vec![false; n];
    }

    let l_vals: Vec<f32> = lab.iter().map(|c| c[0]).collect();
    let eroded = morph_pass(&l_vals, alpha, width, height, true);
    let opening = morph_pass(&eroded, alpha, width, height, false);
    let dilated = morph_pass(&l_vals, alpha, width, height, false);
    let closing = morph_pass(&dilated, alpha, width, height, true);

    let mut raw_mask = vec![false; n];
    for y in 2..(height - 2) {
        for x in 2..(width - 2) {
            let idx = y * width + x;
            if alpha.states[idx] != AlphaState::Opaque {
                continue;
            }
            let lc = l_vals[idx];
            if !lc.is_finite() {
                continue;
            }
            let top_hat = (lc - opening[idx]).abs();
            let bot_hat = (closing[idx] - lc).abs();
            if (top_hat >= TOP_BOTTOM_HAT_THRESH || bot_hat >= TOP_BOTTOM_HAT_THRESH)
                && is_flanked_ridge(&l_vals, alpha, width, x, y, lc)
            {
                raw_mask[idx] = true;
            }
        }
    }

    let mut mask = vec![false; n];
    for y in 2..(height - 2) {
        for x in 2..(width - 2) {
            let idx = y * width + x;
            if raw_mask[idx] && has_8_neighbor(&raw_mask, width, x, y) {
                mask[idx] = true;
            }
        }
    }
    mask
}

fn has_8_neighbor(mask: &[bool], width: usize, x: usize, y: usize) -> bool {
    for dy in -1_isize..=1 {
        let ny = (y as isize + dy) as usize;
        let row = ny * width;
        for dx in -1_isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = (x as isize + dx) as usize;
            if mask[row + nx] {
                return true;
            }
        }
    }
    false
}

fn morph_pass(src: &[f32], alpha: &AlphaMap, w: usize, h: usize, is_min: bool) -> Vec<f32> {
    let n = w * h;
    let mut horiz = vec![0.0_f32; n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = src[row + x];
            for nx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                let ni = row + nx;
                if alpha.states[ni] == AlphaState::Opaque {
                    acc = if is_min {
                        acc.min(src[ni])
                    } else {
                        acc.max(src[ni])
                    };
                }
            }
            horiz[row + x] = acc;
        }
    }
    let mut out = vec![0.0_f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut acc = horiz[y * w + x];
            for ny in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                let ni = ny * w + x;
                if alpha.states[ni] == AlphaState::Opaque {
                    acc = if is_min {
                        acc.min(horiz[ni])
                    } else {
                        acc.max(horiz[ni])
                    };
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn is_flanked_ridge(
    l_vals: &[f32],
    alpha: &AlphaMap,
    width: usize,
    x: usize,
    y: usize,
    lc: f32,
) -> bool {
    const DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
    for (dx, dy) in DIRS {
        for dist in [1_isize, 2] {
            let ia = (y as isize - dy * dist) as usize * width + (x as isize - dx * dist) as usize;
            let ib = (y as isize + dy * dist) as usize * width + (x as isize + dx * dist) as usize;
            if alpha.states[ia] != AlphaState::Opaque || alpha.states[ib] != AlphaState::Opaque {
                continue;
            }
            let (d1, d2) = (l_vals[ia] - lc, l_vals[ib] - lc);
            if d1 * d2 > 0.0 && d1.abs() >= FLANK_CONTRAST_MIN && d2.abs() >= FLANK_CONTRAST_MIN {
                return true;
            }
        }
    }
    false
}
