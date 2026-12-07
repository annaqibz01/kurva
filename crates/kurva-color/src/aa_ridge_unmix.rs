//! Monotonic anti-aliasing ramp unmixing with 4-connected neighborhood support guard.

pub(crate) use crate::aa_ridge_detect::detect_morphological_ridges;
use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::region::dist_sq_oklab;

const RAMP_CONTRAST_MIN: f32 = 0.30;
const RAMP_INTERIOR_MARGIN: f32 = 0.02;
const MIN_SUPPORT_COMPONENT: usize = 4;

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
                if has_supported_4_neighbor(&orig, width, height, x, y, snap) {
                    indices[idx] = snap;
                    coverage[idx] = cov.clamp(0.0, 1.0);
                }
            }
        }
    }
    coverage
}

fn has_supported_4_neighbor(
    orig: &[u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    target: u8,
) -> bool {
    const DIRS4: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    for (dx, dy) in DIRS4 {
        let nx = (x as isize + dx) as usize;
        let ny = (y as isize + dy) as usize;
        let start = ny * w + nx;
        if orig[start] == target && component_at_least_4(orig, w, h, start, target) {
            return true;
        }
    }
    false
}

fn component_at_least_4(orig: &[u8], w: usize, h: usize, start: usize, target: u8) -> bool {
    const DIRS4: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut seen = [0_usize; MIN_SUPPORT_COMPONENT];
    seen[0] = start;
    let mut count = 1_usize;
    let mut head = 0_usize;
    while head < count {
        let curr = seen[head];
        head += 1;
        let cx = (curr % w) as isize;
        let cy = (curr / w) as isize;
        for (dx, dy) in DIRS4 {
            let (nx, ny) = (cx + dx, cy + dy);
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if orig[ni] != target || seen[..count].contains(&ni) {
                continue;
            }
            seen[count] = ni;
            count += 1;
            if count >= MIN_SUPPORT_COMPONENT {
                return true;
            }
        }
    }
    false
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
