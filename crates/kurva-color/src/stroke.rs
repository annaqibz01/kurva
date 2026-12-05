//! Typography, thin-stroke ridge, counter-valley, and micro-glyph protection.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;

/// Minimum Oklab contrast squared for a connected 1-px stroke ridge.
const MIN_CONNECTED_RIDGE_SQ: f32 = 0.015;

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
    width: usize,
    height: usize,
) -> [([f32; 3], [f32; 3]); 4] {
    [
        (
            at_clamped(lab, x - 1, y, width, height),
            at_clamped(lab, x + 1, y, width, height),
        ),
        (
            at_clamped(lab, x, y - 1, width, height),
            at_clamped(lab, x, y + 1, width, height),
        ),
        (
            at_clamped(lab, x - 1, y - 1, width, height),
            at_clamped(lab, x + 1, y + 1, width, height),
        ),
        (
            at_clamped(lab, x + 1, y - 1, width, height),
            at_clamped(lab, x - 1, y + 1, width, height),
        ),
    ]
}

/// Returns `true` when `(x, y)` is a 1D ridge or valley exceeding `min_contrast_sq` on both sides.
pub(crate) fn is_ridge_or_valley(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    width: usize,
    height: usize,
    min_contrast_sq: f32,
) -> bool {
    let c = at_clamped(lab, x, y, width, height);
    for (p_minus, p_plus) in opposing_pairs(lab, x, y, width, height) {
        let dm = [c[0] - p_minus[0], c[1] - p_minus[1], c[2] - p_minus[2]];
        let dp = [c[0] - p_plus[0], c[1] - p_plus[1], c[2] - p_plus[2]];
        let dot = dm[0] * dp[0] + dm[1] * dp[1] + dm[2] * dp[2];
        if dot <= 0.0 {
            continue;
        }
        let dm_sq = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
        let dp_sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        let span_sq = dist_sq_oklab(p_minus, p_plus);
        if dm_sq >= min_contrast_sq
            && dp_sq >= min_contrast_sq
            && span_sq < dm_sq
            && span_sq < dp_sq
        {
            return true;
        }
    }
    false
}

/// Checks if an 8-neighbor lies within `max_dist_sq` in Oklab, distinguishing strokes from 1x1 noise.
fn has_stroke_continuation(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    x: isize,
    y: isize,
    width: usize,
    height: usize,
    max_dist_sq: f32,
) -> bool {
    let c = at_clamped(lab, x, y, width, height);
    for dy in -1_isize..=1 {
        for dx in -1_isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let n_idx = ny as usize * width + nx as usize;
            if alpha.states[n_idx] == AlphaState::Transparent {
                continue;
            }
            if dist_sq_oklab(c, lab[n_idx]) < max_dist_sq {
                return true;
            }
        }
    }
    false
}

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
    let mut stroke_count = 0_usize;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            let xi = x as isize;
            let yi = y as isize;
            let connected_ridge =
                is_ridge_or_valley(lab, xi, yi, width, height, MIN_CONNECTED_RIDGE_SQ)
                    && has_stroke_continuation(
                        lab,
                        alpha,
                        xi,
                        yi,
                        width,
                        height,
                        MIN_CONNECTED_RIDGE_SQ * 4.5,
                    );
            let isolated_dot =
                is_ridge_or_valley(lab, xi, yi, width, height, MICRO_DOT_CONTRAST_SQ);
            if connected_ridge || isolated_dot {
                thin_strokes[idx] = true;
                stroke_count += 1;
            }
        }
    }

    // Rescue medium-contrast 1x1 dots (e.g. gray `i`/`j` dots) only when a stroke sits within 3 px.
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if thin_strokes[idx] || alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            if is_ridge_or_valley(
                lab,
                x as isize,
                y as isize,
                width,
                height,
                NEAR_STROKE_DOT_SQ,
            ) && has_nearby_stroke(&thin_strokes, x, y, width, height, 3)
            {
                thin_strokes[idx] = true;
                stroke_count += 1;
            }
        }
    }

    // Flag 1-px gap valleys sandwiched between two protected stroke walls (e.g. small glyph counters).
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let idx = y * width + x;
            if thin_strokes[idx] || alpha.states[idx] == AlphaState::Transparent {
                continue;
            }
            let horiz_wall = thin_strokes[idx - 1] && thin_strokes[idx + 1];
            let vert_wall = thin_strokes[idx - width] && thin_strokes[idx + width];
            if (horiz_wall || vert_wall)
                && is_ridge_or_valley(
                    lab,
                    x as isize,
                    y as isize,
                    width,
                    height,
                    MIN_CONNECTED_RIDGE_SQ,
                )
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
