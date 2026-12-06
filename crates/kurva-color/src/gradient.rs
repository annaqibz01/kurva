//! Oklab perceptual gradient estimation and multi-scale flat-interior vs. transition classification.

use crate::alpha::{AlphaMap, AlphaState};
use crate::gradient_ops::{
    is_aa_ramp, is_aa_ramp_interior, sobel, sobel_from_taps, BASE_GRAD_THRESHOLD,
};
use crate::stroke::{self, is_ridge_or_valley, is_ridge_or_valley_interior};

/// Classification of a pixel's local neighborhood in Oklab space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelKind {
    /// Pixel lies inside a uniform or smoothly consistent region.
    FlatInterior,
    /// Pixel lies on an anti-aliased edge, alpha border, or color transition ramp.
    Transition,
}

/// Per-pixel interior/transition classification, gradient magnitudes, normals, and stroke masks.
pub struct GradientMap {
    pub kinds: Vec<PixelKind>,
    pub magnitudes: Vec<f32>,
    pub normals: Vec<[i8; 2]>,
    pub thin_strokes: Vec<bool>,
    pub protected_valleys: Vec<bool>,
    pub thin_stroke_count: usize,
}

impl GradientMap {
    #[inline]
    pub(crate) fn normal_at(&self, idx: usize) -> [f32; 2] {
        let q = self.normals[idx];
        [f32::from(q[0]) / 127.0, f32::from(q[1]) / 127.0]
    }
}

/// Minimum fraction (percentage) of opaque pixels required to be `FlatInterior`.
const MIN_INTERIOR_PERCENT: usize = 15;

/// Fallback percentile used when flat-interior coverage is below the minimum.
const FALLBACK_PERCENTILE: usize = 25;

const PARALLEL_PIXEL_THRESHOLD: usize = 262_144;

struct RowBuffers<'a> {
    mags: &'a mut [f32],
    norms: &'a mut [[i8; 2]],
    kinds: &'a mut [PixelKind],
}

fn classify_rows(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    strokes: &stroke::StrokeMasks,
    (width, height): (usize, usize),
    (y_start, y_end): (usize, usize),
    edge_sq: f32,
    out: RowBuffers<'_>,
) -> (usize, usize) {
    let (mut flat_count, mut opaque_total) = (0_usize, 0_usize);
    for y in y_start..y_end {
        let row_off = (y - y_start) * width;
        let (sobel_in, ramp_in) = (y > 0 && y + 1 < height, y >= 2 && y + 2 < height);
        for x in 0..width {
            let (idx, li) = (y * width + x, row_off + x);
            let (mag, normal) = if sobel_in && x > 0 && x + 1 < width {
                let w = width;
                sobel_from_taps(&[
                    lab[idx - w - 1],
                    lab[idx - w],
                    lab[idx - w + 1],
                    lab[idx - 1],
                    lab[idx + 1],
                    lab[idx + w - 1],
                    lab[idx + w],
                    lab[idx + w + 1],
                ])
            } else {
                sobel(lab, x as isize, y as isize, width, height)
            };
            out.mags[li] = mag;
            out.norms[li] = [
                (normal[0].clamp(-1.0, 1.0) * 127.0).round() as i8,
                (normal[1].clamp(-1.0, 1.0) * 127.0).round() as i8,
            ];
            if alpha.states[idx] != AlphaState::Opaque {
                out.kinds[li] = PixelKind::Transition;
                continue;
            }
            opaque_total += 1;
            let is_stroke = strokes.thin_strokes[idx] || strokes.protected_valleys[idx];
            let weak_ripple = if is_stroke {
                false
            } else if sobel_in && x > 0 && x + 1 < width {
                is_ridge_or_valley_interior(lab, idx, width, edge_sq)
            } else {
                is_ridge_or_valley(lab, x as isize, y as isize, width, height, edge_sq)
            };
            let aa = !is_stroke
                && !weak_ripple
                && if ramp_in && x >= 2 && x + 2 < width {
                    is_aa_ramp_interior(lab, idx, width, normal, mag)
                } else {
                    is_aa_ramp(lab, x as isize, y as isize, width, height, normal, mag)
                };
            out.kinds[li] = if !is_stroke && (weak_ripple || aa) {
                PixelKind::Transition
            } else {
                flat_count += 1;
                PixelKind::FlatInterior
            };
        }
    }
    (flat_count, opaque_total)
}

/// Classifies every pixel into `FlatInterior` or `Transition` with alpha and typography awareness.
pub fn classify(lab: &[[f32; 3]], alpha: &AlphaMap, width: usize, height: usize) -> GradientMap {
    let total = width * height;
    let edge_sq = BASE_GRAD_THRESHOLD * BASE_GRAD_THRESHOLD;
    let strokes = stroke::protect_strokes(lab, alpha, width, height);
    let mut magnitudes = vec![0.0_f32; total];
    let mut normals = vec![[0_i8; 2]; total];
    let mut kinds = vec![PixelKind::Transition; total];

    let threads = if total >= PARALLEL_PIXEL_THRESHOLD && height > 1 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    let (flat_count, opaque_total) = if threads <= 1 {
        let out = RowBuffers {
            mags: &mut magnitudes,
            norms: &mut normals,
            kinds: &mut kinds,
        };
        classify_rows(
            lab,
            alpha,
            &strokes,
            (width, height),
            (0, height),
            edge_sq,
            out,
        )
    } else {
        let rows = height.div_ceil(threads);
        let chunk = rows * width;
        let mut results = vec![(0_usize, 0_usize); height.div_ceil(rows)];
        std::thread::scope(|scope| {
            let strokes_ref = &strokes;
            for (ci, (((mags, norms), knd), r)) in magnitudes
                .chunks_mut(chunk)
                .zip(normals.chunks_mut(chunk))
                .zip(kinds.chunks_mut(chunk))
                .zip(results.iter_mut())
                .enumerate()
            {
                let (y0, y1) = (ci * rows, (ci * rows + mags.len() / width).min(height));
                scope.spawn(move || {
                    let out = RowBuffers {
                        mags,
                        norms,
                        kinds: knd,
                    };
                    *r = classify_rows(
                        lab,
                        alpha,
                        strokes_ref,
                        (width, height),
                        (y0, y1),
                        edge_sq,
                        out,
                    );
                });
            }
        });
        results
            .into_iter()
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    };

    if opaque_total > 0 && flat_count * 100 < opaque_total * MIN_INTERIOR_PERCENT {
        let mut opaque_mags: Vec<f32> = magnitudes
            .iter()
            .zip(alpha.states.iter())
            .filter_map(|(&m, &s)| (s == AlphaState::Opaque).then_some(m))
            .collect();
        opaque_mags.sort_by(f32::total_cmp);
        let pct_idx = (opaque_mags.len() * FALLBACK_PERCENTILE / 100).min(opaque_mags.len() - 1);
        let thresh = opaque_mags[pct_idx].max(BASE_GRAD_THRESHOLD);
        for (idx, ((k, &mag), &s)) in kinds
            .iter_mut()
            .zip(magnitudes.iter())
            .zip(alpha.states.iter())
            .enumerate()
        {
            *k = if s != AlphaState::Opaque {
                PixelKind::Transition
            } else if strokes.thin_strokes[idx] || strokes.protected_valleys[idx] || mag <= thresh {
                PixelKind::FlatInterior
            } else {
                PixelKind::Transition
            };
        }
    }

    GradientMap {
        kinds,
        magnitudes,
        normals,
        thin_strokes: strokes.thin_strokes,
        protected_valleys: strokes.protected_valleys,
        thin_stroke_count: strokes.stroke_count,
    }
}
