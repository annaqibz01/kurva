//! Typography, thin-stroke ridge, counter-valley, and micro-glyph protection.

use crate::alpha::{AlphaMap, AlphaState};
pub(crate) use crate::stroke_ops::{
    at_clamped, is_ridge_or_valley, is_ridge_or_valley_interior, opposing_pairs,
};
use crate::stroke_ops::{
    has_stroke_continuation, has_stroke_continuation_interior, is_directional_hatch_interior,
    is_stroke_ridge_interior, sits_on_high_contrast_aa_ramp,
    sits_on_high_contrast_aa_ramp_interior, stroke_ridge_pair_ok, MIN_CONNECTED_RIDGE_SQ,
};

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
