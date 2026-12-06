//! Low-level ridge, valley, anti-aliasing ramp, and directional hatch pixel predicates.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

/// Minimum Oklab contrast squared for a connected 1-px stroke ridge.
pub(crate) const MIN_CONNECTED_RIDGE_SQ: f32 = 0.028;

/// Minimum Oklab contrast squared for a connected 1-px fine hatching ridge (>= 2 aligned pixels).
const HATCH_RIDGE_SQ: f32 = 0.010;

#[inline]
pub(crate) fn at_clamped(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    width: usize,
    height: usize,
) -> [f32; 3] {
    let cx = x.clamp(0, width as isize - 1) as usize;
    let cy = y.clamp(0, height as isize - 1) as usize;
    lab[cy * width + cx]
}

#[inline]
pub(crate) fn opposing_pairs(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    w: usize,
    h: usize,
) -> [([f32; 3], [f32; 3]); 4] {
    [
        (
            at_clamped(lab, x - 1, y, w, h),
            at_clamped(lab, x + 1, y, w, h),
        ),
        (
            at_clamped(lab, x, y - 1, w, h),
            at_clamped(lab, x, y + 1, w, h),
        ),
        (
            at_clamped(lab, x - 1, y - 1, w, h),
            at_clamped(lab, x + 1, y + 1, w, h),
        ),
        (
            at_clamped(lab, x + 1, y - 1, w, h),
            at_clamped(lab, x - 1, y + 1, w, h),
        ),
    ]
}

#[inline]
fn ridge_pair_ok(c: [f32; 3], p_minus: [f32; 3], p_plus: [f32; 3], min_contrast_sq: f32) -> bool {
    let dm = [c[0] - p_minus[0], c[1] - p_minus[1], c[2] - p_minus[2]];
    let dp = [c[0] - p_plus[0], c[1] - p_plus[1], c[2] - p_plus[2]];
    if dm[0] * dp[0] + dm[1] * dp[1] + dm[2] * dp[2] <= 0.0 {
        return false;
    }
    let dm_sq = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
    let dp_sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
    let span_sq = dist_sq_oklab(p_minus, p_plus);
    dm_sq >= min_contrast_sq && dp_sq >= min_contrast_sq && span_sq < dm_sq && span_sq < dp_sq
}

#[inline]
pub(crate) fn stroke_ridge_pair_ok(
    c: [f32; 3],
    p_minus: [f32; 3],
    p_plus: [f32; 3],
    min_contrast_sq: f32,
) -> bool {
    let dm = [c[0] - p_minus[0], c[1] - p_minus[1], c[2] - p_minus[2]];
    let dp = [c[0] - p_plus[0], c[1] - p_plus[1], c[2] - p_plus[2]];
    if dm[0] * dp[0] + dm[1] * dp[1] + dm[2] * dp[2] <= 0.0 {
        return false;
    }
    let dm_sq = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
    let dp_sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
    let min_side = dm_sq.min(dp_sq);
    if min_side < min_contrast_sq {
        return false;
    }
    let span_sq = dist_sq_oklab(p_minus, p_plus);
    span_sq < min_side * 0.65
}

/// Returns `true` when `c` sits near the middle of a high-contrast monotonic opposing
/// boundary ramp `(pa -> pb)` (e.g. an AA pixel along a curved Black/White edge).
#[inline]
fn is_mid_aa_ramp_pair(c: [f32; 3], pa: [f32; 3], pb: [f32; 3]) -> bool {
    let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if ab_sq < 0.16 {
        return false;
    }
    let dca = dist_sq_oklab(c, pa);
    let dcb = dist_sq_oklab(c, pb);
    if dca < 0.032 || dcb < 0.032 {
        return false;
    }
    let ac = [c[0] - pa[0], c[1] - pa[1], c[2] - pa[2]];
    let proj = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_sq;
    if !(0.12..=0.88).contains(&proj) {
        return false;
    }
    let interp = [
        pa[0] + proj * ab[0],
        pa[1] + proj * ab[1],
        pa[2] + proj * ab[2],
    ];
    dist_sq_oklab(c, interp) <= 0.08 * ab_sq
}

#[inline]
pub(crate) fn sits_on_high_contrast_aa_ramp_interior(
    lab: &[[f32; 3]],
    idx: usize,
    w: usize,
) -> bool {
    let c = lab[idx];
    is_mid_aa_ramp_pair(c, lab[idx - 1], lab[idx + 1])
        || is_mid_aa_ramp_pair(c, lab[idx - w], lab[idx + w])
        || is_mid_aa_ramp_pair(c, lab[idx - w - 1], lab[idx + w + 1])
        || is_mid_aa_ramp_pair(c, lab[idx - w + 1], lab[idx + w - 1])
}

#[inline]
pub(crate) fn sits_on_high_contrast_aa_ramp(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    w: usize,
    h: usize,
) -> bool {
    let c = at_clamped(lab, x, y, w, h);
    opposing_pairs(lab, x, y, w, h)
        .into_iter()
        .any(|(pa, pb)| is_mid_aa_ramp_pair(c, pa, pb))
}

#[inline]
fn hatch_ridge_pair_ok(
    c: [f32; 3],
    p_minus: [f32; 3],
    p_plus: [f32; 3],
    min_contrast_sq: f32,
) -> bool {
    let dm = [c[0] - p_minus[0], c[1] - p_minus[1], c[2] - p_minus[2]];
    let dp = [c[0] - p_plus[0], c[1] - p_plus[1], c[2] - p_plus[2]];
    if dm[0] * dp[0] + dm[1] * dp[1] + dm[2] * dp[2] <= 0.0 {
        return false;
    }
    let dm_sq = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
    let dp_sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
    let min_side = dm_sq.min(dp_sq);
    if min_side < min_contrast_sq {
        return false;
    }
    let span_sq = dist_sq_oklab(p_minus, p_plus);
    span_sq <= 0.0035 && span_sq < min_side * 0.25
}

#[inline]
pub(crate) fn is_directional_hatch_interior(lab: &[[f32; 3]], idx: usize, w: usize) -> bool {
    let c = lab[idx];
    if hatch_ridge_pair_ok(c, lab[idx - w], lab[idx + w], HATCH_RIDGE_SQ) {
        let same_h = (dist_sq_oklab(c, lab[idx - 1]) < HATCH_RIDGE_SQ * 0.8
            && hatch_ridge_pair_ok(
                lab[idx - 1],
                lab[idx - 1 - w],
                lab[idx - 1 + w],
                HATCH_RIDGE_SQ * 0.8,
            ))
            || (dist_sq_oklab(c, lab[idx + 1]) < HATCH_RIDGE_SQ * 0.8
                && hatch_ridge_pair_ok(
                    lab[idx + 1],
                    lab[idx + 1 - w],
                    lab[idx + 1 + w],
                    HATCH_RIDGE_SQ * 0.8,
                ));
        if same_h {
            return true;
        }
    }
    if hatch_ridge_pair_ok(c, lab[idx - 1], lab[idx + 1], HATCH_RIDGE_SQ) {
        let same_v = (dist_sq_oklab(c, lab[idx - w]) < HATCH_RIDGE_SQ * 0.8
            && hatch_ridge_pair_ok(
                lab[idx - w],
                lab[idx - w - 1],
                lab[idx - w + 1],
                HATCH_RIDGE_SQ * 0.8,
            ))
            || (dist_sq_oklab(c, lab[idx + w]) < HATCH_RIDGE_SQ * 0.8
                && hatch_ridge_pair_ok(
                    lab[idx + w],
                    lab[idx + w - 1],
                    lab[idx + w + 1],
                    HATCH_RIDGE_SQ * 0.8,
                ));
        if same_v {
            return true;
        }
    }
    false
}

/// Returns `true` when `(x, y)` is a 1D ridge or valley exceeding `min_contrast_sq` on both sides.
pub(crate) fn is_ridge_or_valley(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    w: usize,
    h: usize,
    min_contrast_sq: f32,
) -> bool {
    if x > 0 && y > 0 && (x as usize) + 1 < w && (y as usize) + 1 < h {
        return is_ridge_or_valley_interior(lab, y as usize * w + x as usize, w, min_contrast_sq);
    }
    let c = at_clamped(lab, x, y, w, h);
    opposing_pairs(lab, x, y, w, h)
        .into_iter()
        .any(|(pm, pp)| ridge_pair_ok(c, pm, pp, min_contrast_sq))
}

#[inline]
pub(crate) fn is_ridge_or_valley_interior(
    lab: &[[f32; 3]],
    idx: usize,
    w: usize,
    min_contrast_sq: f32,
) -> bool {
    let c = lab[idx];
    ridge_pair_ok(c, lab[idx - 1], lab[idx + 1], min_contrast_sq)
        || ridge_pair_ok(c, lab[idx - w], lab[idx + w], min_contrast_sq)
        || ridge_pair_ok(c, lab[idx - w - 1], lab[idx + w + 1], min_contrast_sq)
        || ridge_pair_ok(c, lab[idx - w + 1], lab[idx + w - 1], min_contrast_sq)
}

#[inline]
pub(crate) fn is_stroke_ridge_interior(
    lab: &[[f32; 3]],
    idx: usize,
    w: usize,
    min_contrast_sq: f32,
) -> bool {
    let c = lab[idx];
    stroke_ridge_pair_ok(c, lab[idx - 1], lab[idx + 1], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w], lab[idx + w], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w - 1], lab[idx + w + 1], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w + 1], lab[idx + w - 1], min_contrast_sq)
}

#[inline]
pub(crate) fn has_stroke_continuation_interior(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    idx: usize,
    w: usize,
    max_dist_sq: f32,
) -> bool {
    let c = lab[idx];
    [
        idx - w - 1,
        idx - w,
        idx - w + 1,
        idx - 1,
        idx + 1,
        idx + w - 1,
        idx + w,
        idx + w + 1,
    ]
    .into_iter()
    .any(|n| alpha.states[n] != AlphaState::Transparent && dist_sq_oklab(c, lab[n]) < max_dist_sq)
}

/// Checks if an 8-neighbor lies within `max_dist_sq` in Oklab, distinguishing strokes from 1x1 noise.
pub(crate) fn has_stroke_continuation(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    x: isize,
    y: isize,
    w: usize,
    h: usize,
    max_dist_sq: f32,
) -> bool {
    let c = at_clamped(lab, x, y, w, h);
    for dy in -1_isize..=1 {
        for dx in -1_isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let (nx, ny) = (x + dx, y + dy);
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let n_idx = ny as usize * w + nx as usize;
                if alpha.states[n_idx] != AlphaState::Transparent
                    && dist_sq_oklab(c, lab[n_idx]) < max_dist_sq
                {
                    return true;
                }
            }
        }
    }
    false
}
