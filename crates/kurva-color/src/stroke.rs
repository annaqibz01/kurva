//! Typography, thin-stroke ridge, counter-valley, and micro-glyph protection.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

/// Minimum Oklab contrast squared for a connected 1-px stroke ridge.
const MIN_CONNECTED_RIDGE_SQ: f32 = 0.028;

/// Minimum Oklab contrast squared for a connected 1-px fine hatching ridge (>= 2 aligned pixels).
const HATCH_RIDGE_SQ: f32 = 0.010;

/// High-contrast floor allowing isolated 1-2 px ink micro-dots (punctuation, `i`/`j` dots).
const MICRO_DOT_CONTRAST_SQ: f32 = 0.45;

/// Medium-contrast floor for 1x1 dots that sit near an existing stroke (e.g. `i`/`j` dot above stem).
const NEAR_STROKE_DOT_SQ: f32 = 0.08;

/// Output masks protecting fine typography and line art from erosion or bridging.
pub struct StrokeMasks {
    pub thin_strokes: Vec<bool>,
    pub protected_valleys: Vec<bool>,
    pub stroke_count: usize,
}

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
fn stroke_ridge_pair_ok(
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
fn sits_on_high_contrast_aa_ramp_interior(lab: &[[f32; 3]], idx: usize, w: usize) -> bool {
    let c = lab[idx];
    is_mid_aa_ramp_pair(c, lab[idx - 1], lab[idx + 1])
        || is_mid_aa_ramp_pair(c, lab[idx - w], lab[idx + w])
        || is_mid_aa_ramp_pair(c, lab[idx - w - 1], lab[idx + w + 1])
        || is_mid_aa_ramp_pair(c, lab[idx - w + 1], lab[idx + w - 1])
}

#[inline]
fn sits_on_high_contrast_aa_ramp(lab: &[[f32; 3]], x: isize, y: isize, w: usize, h: usize) -> bool {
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
fn is_directional_hatch_interior(lab: &[[f32; 3]], idx: usize, w: usize) -> bool {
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
fn is_stroke_ridge_interior(lab: &[[f32; 3]], idx: usize, w: usize, min_contrast_sq: f32) -> bool {
    let c = lab[idx];
    stroke_ridge_pair_ok(c, lab[idx - 1], lab[idx + 1], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w], lab[idx + w], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w - 1], lab[idx + w + 1], min_contrast_sq)
        || stroke_ridge_pair_ok(c, lab[idx - w + 1], lab[idx + w - 1], min_contrast_sq)
}

#[inline]
fn has_stroke_continuation_interior(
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
fn has_stroke_continuation(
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

fn protect_stroke_rows(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    y_start: usize,
    y_end: usize,
    out: &mut [bool],
) -> usize {
    let mut local_count = 0_usize;
    let cont_tol = MIN_CONNECTED_RIDGE_SQ * 2.5;
    for y in y_start..y_end {
        let row_out = &mut out[(y - y_start) * width..(y - y_start + 1) * width];
        let interior_y = y > 0 && y + 1 < height;
        for (x, slot) in row_out.iter_mut().enumerate().take(width) {
            let idx = y * width + x;
            if alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            let hit = if interior_y && x > 0 && x + 1 < width {
                if sits_on_high_contrast_aa_ramp_interior(lab, idx, width) {
                    false
                } else {
                    (is_stroke_ridge_interior(lab, idx, width, MIN_CONNECTED_RIDGE_SQ)
                        && has_stroke_continuation_interior(lab, alpha, idx, width, cont_tol))
                        || is_ridge_or_valley_interior(lab, idx, width, MICRO_DOT_CONTRAST_SQ)
                        || (x >= 2
                            && x + 2 < width
                            && y >= 2
                            && y + 2 < height
                            && is_directional_hatch_interior(lab, idx, width))
                }
            } else {
                let xi = x as isize;
                let yi = y as isize;
                if sits_on_high_contrast_aa_ramp(lab, xi, yi, width, height) {
                    false
                } else {
                    (opposing_pairs(lab, xi, yi, width, height)
                        .into_iter()
                        .any(|(pm, pp)| {
                            stroke_ridge_pair_ok(lab[idx], pm, pp, MIN_CONNECTED_RIDGE_SQ)
                        })
                        && has_stroke_continuation(lab, alpha, xi, yi, width, height, cont_tol))
                        || is_ridge_or_valley(lab, xi, yi, width, height, MICRO_DOT_CONTRAST_SQ)
                }
            };
            if hit {
                *slot = true;
                local_count += 1;
            }
        }
    }
    local_count
}

const PARALLEL_PIXEL_THRESHOLD: usize = 262_144;

/// Detects thin typography strokes, high-contrast punctuation micro-dots, and narrow inner counters.
pub fn protect_strokes(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> StrokeMasks {
    let total = width * height;
    let mut thin_strokes = vec![false; total];
    let mut protected_valleys = vec![false; total];

    let threads = if total >= PARALLEL_PIXEL_THRESHOLD && height > 1 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    let mut stroke_count = if threads <= 1 {
        protect_stroke_rows(lab, alpha, width, height, 0, height, &mut thin_strokes)
    } else {
        let rows_per_chunk = height.div_ceil(threads);
        let mut counts = vec![0_usize; height.div_ceil(rows_per_chunk)];
        std::thread::scope(|scope| {
            for (chunk_idx, (dst, cnt_slot)) in thin_strokes
                .chunks_mut(rows_per_chunk * width)
                .zip(counts.iter_mut())
                .enumerate()
            {
                let y0 = chunk_idx * rows_per_chunk;
                let y1 = (y0 + dst.len() / width).min(height);
                scope.spawn(move || {
                    *cnt_slot = protect_stroke_rows(lab, alpha, width, height, y0, y1, dst);
                });
            }
        });
        counts.into_iter().sum()
    };

    if stroke_count == 0 {
        return StrokeMasks {
            thin_strokes,
            protected_valleys,
            stroke_count: 0,
        };
    }

    let row_has_stroke: Vec<bool> = thin_strokes
        .chunks_exact(width)
        .map(|row| row.iter().any(|&v| v))
        .collect();

    // Rescue medium-contrast 1x1 dots (e.g. gray `i`/`j` dots) only when a stroke sits within 3 px.
    for y in 0..height {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 3).min(height - 1);
        if !row_has_stroke[y0..=y1].iter().any(|&has| has) {
            continue;
        }
        let interior_y = y > 0 && y + 1 < height;
        for x in 0..width {
            let idx = y * width + x;
            if thin_strokes[idx] || alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            let near_ridge = if interior_y && x > 0 && x + 1 < width {
                is_ridge_or_valley_interior(lab, idx, width, NEAR_STROKE_DOT_SQ)
            } else {
                is_ridge_or_valley(
                    lab,
                    x as isize,
                    y as isize,
                    width,
                    height,
                    NEAR_STROKE_DOT_SQ,
                )
            };
            if near_ridge && has_nearby_stroke(&thin_strokes, x, y, width, height, 3) {
                thin_strokes[idx] = true;
                stroke_count += 1;
            }
        }
    }

    // Flag 1-px gap valleys sandwiched between two protected stroke walls (e.g. small glyph counters).
    for y in 1..height.saturating_sub(1) {
        if !(row_has_stroke[y] || (row_has_stroke[y - 1] && row_has_stroke[y + 1])) {
            continue;
        }
        for x in 1..width.saturating_sub(1) {
            let idx = y * width + x;
            if thin_strokes[idx] || alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            let horiz_wall = thin_strokes[idx - 1] && thin_strokes[idx + 1];
            let vert_wall = thin_strokes[idx - width] && thin_strokes[idx + width];
            if (horiz_wall || vert_wall)
                && is_ridge_or_valley_interior(lab, idx, width, MIN_CONNECTED_RIDGE_SQ)
            {
                protected_valleys[idx] = true;
            }
        }
    }

    StrokeMasks {
        thin_strokes,
        protected_valleys,
        stroke_count,
    }
}

fn has_nearby_stroke(
    thin_strokes: &[bool],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    radius: usize,
) -> bool {
    let x0 = x.saturating_sub(radius);
    let x1 = (x + radius).min(width - 1);
    let y0 = y.saturating_sub(radius);
    let y1 = (y + radius).min(height - 1);
    for ny in y0..=y1 {
        for nx in x0..=x1 {
            if (nx != x || ny != y) && thin_strokes[ny * width + nx] {
                return true;
            }
        }
    }
    false
}
