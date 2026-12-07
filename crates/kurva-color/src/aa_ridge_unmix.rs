//! Morphological 1-2 px ridge protection and monotonic anti-aliasing ramp unmixing.

use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::region::dist_sq_oklab;

const TOP_BOTTOM_HAT_THRESH: f32 = 0.18;
const FLANK_CONTRAST_MIN: f32 = 0.15;
const RAMP_CONTRAST_MIN: f32 = 0.30;
const RAMP_INTERIOR_MARGIN: f32 = 0.02;

/// Detects thin 1-2 px dark/light ink ridges and fine hatching lines using
/// Oklab luminance (`L`) 5x5 morphological Top-Hat and Bottom-Hat filtering.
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

    let mut mask = vec![false; n];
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
                mask[idx] = true;
            }
        }
    }
    mask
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

/// Absorbs monotonic 1-2 px anti-aliasing transition ramps between distinct
/// high-contrast plateaus into the nearer plateau index while returning
/// continuous sub-pixel edge coverage weights (`0.0..=1.0`).
pub(crate) fn absorb_monotonic_aa_ramps(
    lab: &[[f32; 3]],
    palette_lab: &[[f32; 3]],
    ridge_mask: &[bool],
    alpha: &AlphaMap,
    indices: &mut [u8],
    width: usize,
    height: usize,
) -> Vec<f32> {
    let n = width.saturating_mul(height);
    let mut coverage = vec![1.0_f32; n];
    if width < 3 || height < 3 || palette_lab.len() <= 1 || indices.len() != n {
        return coverage;
    }

    let orig = indices.to_vec();
    const DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let idx = y * width + x;
            if ridge_mask.get(idx).copied().unwrap_or(false)
                || alpha.states[idx] != AlphaState::Opaque
                || orig[idx] == TRANSPARENT_INDEX
                || !lab[idx][0].is_finite()
            {
                continue;
            }
            let mut best: Option<(u8, f32, f32)> = None;
            for (dx, dy) in DIRS {
                if let Some((snap, cov, span)) =
                    check_ramp_dir(lab, palette_lab, alpha, &orig, width, height, x, y, dx, dy)
                {
                    if best.is_none_or(|(_, _, best_s)| span > best_s) {
                        best = Some((snap, cov, span));
                    }
                }
            }
            if let Some((snap, cov, _)) = best {
                indices[idx] = snap;
                coverage[idx] = cov.clamp(0.0, 1.0);
            }
        }
    }
    coverage
}

#[allow(clippy::too_many_arguments)]
fn check_ramp_dir(
    lab: &[[f32; 3]],
    palette_lab: &[[f32; 3]],
    alpha: &AlphaMap,
    orig: &[u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    dx: isize,
    dy: isize,
) -> Option<(u8, f32, f32)> {
    let idx = y * w + x;
    let lc = lab[idx][0];
    let (wi, hi) = (w as isize, h as isize);

    for (o1, o2) in [(-1_isize, 1_isize), (-1, 2), (-2, 1)] {
        let (ax, ay) = (x as isize + dx * o1, y as isize + dy * o1);
        let (bx, by) = (x as isize + dx * o2, y as isize + dy * o2);
        if ax < 0 || ay < 0 || bx < 0 || by < 0 || ax >= wi || ay >= hi || bx >= wi || by >= hi {
            continue;
        }
        let (ia, ib) = (ay as usize * w + ax as usize, by as usize * w + bx as usize);
        if alpha.states[ia] != AlphaState::Opaque || alpha.states[ib] != AlphaState::Opaque {
            continue;
        }
        let (pa, pb) = (orig[ia], orig[ib]);
        if pa == TRANSPARENT_INDEX
            || pb == TRANSPARENT_INDEX
            || pa == pb
            || usize::from(pa) >= palette_lab.len()
            || usize::from(pb) >= palette_lab.len()
        {
            continue;
        }
        let (la, lb) = (lab[ia][0], lab[ib][0]);
        let (l_low, l_high) = if la < lb { (la, lb) } else { (lb, la) };
        let span = l_high - l_low;
        if span < RAMP_CONTRAST_MIN
            || lc <= l_low + RAMP_INTERIOR_MARGIN
            || lc >= l_high - RAMP_INTERIOR_MARGIN
        {
            continue;
        }
        if !monotonic_two_px(lab, w, x, y, dx, dy, o1, o2, la, lc, lb) {
            continue;
        }
        let da = dist_sq_oklab(lab[idx], palette_lab[usize::from(pa)]);
        let db = dist_sq_oklab(lab[idx], palette_lab[usize::from(pb)]);
        let snap = if da <= db { pa } else { pb };
        return Some((snap, ((lc - l_low) / span).clamp(0.0, 1.0), span));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn monotonic_two_px(
    lab: &[[f32; 3]],
    w: usize,
    x: usize,
    y: usize,
    dx: isize,
    dy: isize,
    o1: isize,
    o2: isize,
    la: f32,
    lc: f32,
    lb: f32,
) -> bool {
    if o1 == -1 && o2 == 2 {
        let lm = lab[(y as isize + dy) as usize * w + (x as isize + dx) as usize][0];
        (la < lb && la < lc && lc <= lm && lm < lb) || (la > lb && la > lc && lc >= lm && lm > lb)
    } else if o1 == -2 && o2 == 1 {
        let lm = lab[(y as isize - dy) as usize * w + (x as isize - dx) as usize][0];
        (la < lb && la < lm && lm <= lc && lc < lb) || (la > lb && la > lm && lm >= lc && lc > lb)
    } else {
        true
    }
}
