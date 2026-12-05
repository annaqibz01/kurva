//! Oklab perceptual gradient estimation and multi-scale flat-interior vs. transition classification.

use crate::alpha::{AlphaMap, AlphaState};
use crate::region::dist_sq_oklab;
use crate::stroke::{self, at_clamped, is_ridge_or_valley, opposing_pairs};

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
    pub normals: Vec<[f32; 2]>,
    pub thin_strokes: Vec<bool>,
    pub protected_valleys: Vec<bool>,
    pub thin_stroke_count: usize,
}

/// Base Oklab gradient magnitude threshold separating flat interiors from edges.
const BASE_GRAD_THRESHOLD: f32 = 0.055;

/// Secondary magnitude threshold for wide 2-3 px anti-aliased transition fringes.
const WIDE_RAMP_GRAD_THRESHOLD: f32 = 0.024;

/// Minimum fraction (percentage) of opaque pixels required to be `FlatInterior`.
const MIN_INTERIOR_PERCENT: usize = 15;

/// Fallback percentile used when flat-interior coverage is below the minimum.
const FALLBACK_PERCENTILE: usize = 25;

/// Computes normalized 3x3 Sobel gradient magnitude and unit edge normal in Oklab space.
fn sobel(lab: &[[f32; 3]], x: isize, y: isize, width: usize, height: usize) -> (f32, [f32; 2]) {
    let tl = at_clamped(lab, x - 1, y - 1, width, height);
    let tc = at_clamped(lab, x, y - 1, width, height);
    let tr = at_clamped(lab, x + 1, y - 1, width, height);
    let ml = at_clamped(lab, x - 1, y, width, height);
    let mr = at_clamped(lab, x + 1, y, width, height);
    let bl = at_clamped(lab, x - 1, y + 1, width, height);
    let bc = at_clamped(lab, x, y + 1, width, height);
    let br = at_clamped(lab, x + 1, y + 1, width, height);

    let mut gx = [0.0_f32; 3];
    let mut gy = [0.0_f32; 3];
    let mut grad_sq = 0.0_f32;
    let mut best_c = 0_usize;
    let mut best_c_sq = -1.0_f32;

    for c in 0..3 {
        let cx = (tr[c] + 2.0 * mr[c] + br[c] - tl[c] - 2.0 * ml[c] - bl[c]) * 0.25;
        let cy = (bl[c] + 2.0 * bc[c] + br[c] - tl[c] - 2.0 * tc[c] - tr[c]) * 0.25;
        gx[c] = cx;
        gy[c] = cy;
        let c_sq = cx * cx + cy * cy;
        grad_sq += c_sq;
        if c_sq > best_c_sq {
            best_c_sq = c_sq;
            best_c = c;
        }
    }

    let (ref_x, ref_y) = (gx[best_c], gy[best_c]);
    let (mut sx, mut sy) = (0.0_f32, 0.0_f32);
    for c in 0..3 {
        let sign = if gx[c] * ref_x + gy[c] * ref_y >= 0.0 {
            1.0
        } else {
            -1.0
        };
        sx += sign * gx[c];
        sy += sign * gy[c];
    }
    let norm = (sx * sx + sy * sy).sqrt();
    let normal = if norm > 1e-6 {
        [sx / norm, sy / norm]
    } else {
        [0.0, 0.0]
    };
    (grad_sq.sqrt(), normal)
}

/// Returns `true` if `center` lies monotonically between opposing neighbors at 1-px or 2-px reach.
fn is_aa_ramp(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    width: usize,
    height: usize,
    normal: [f32; 2],
    mag: f32,
) -> bool {
    let c = at_clamped(lab, x, y, width, height);
    if mag > BASE_GRAD_THRESHOLD {
        for (p1, p2) in opposing_pairs(lab, x, y, width, height) {
            let dot = (p1[0] - c[0]) * (p2[0] - c[0])
                + (p1[1] - c[1]) * (p2[1] - c[1])
                + (p1[2] - c[2]) * (p2[2] - c[2]);
            if dot < -1e-5 {
                return true;
            }
        }
    }

    // Multi-scale check along the edge normal for 2-3 px wide anti-aliased edge fringes.
    if mag > WIDE_RAMP_GRAD_THRESHOLD && (normal[0] * normal[0] + normal[1] * normal[1]) > 0.25 {
        let nx = normal[0];
        let ny = normal[1];
        for (s_neg, s_pos) in [(1.0_f32, 2.0_f32), (2.0, 1.0), (2.0, 2.0)] {
            let p1 = at_clamped(
                lab,
                (x as f32 - s_neg * nx).round() as isize,
                (y as f32 - s_neg * ny).round() as isize,
                width,
                height,
            );
            let p2 = at_clamped(
                lab,
                (x as f32 + s_pos * nx).round() as isize,
                (y as f32 + s_pos * ny).round() as isize,
                width,
                height,
            );
            let ab = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
            let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if ab_sq < 0.008 {
                continue;
            }
            let ac = [c[0] - p1[0], c[1] - p1[1], c[2] - p1[2]];
            let proj = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_sq;
            if (0.04..=0.96).contains(&proj) {
                let perp_pt = [
                    p1[0] + proj * ab[0],
                    p1[1] + proj * ab[1],
                    p1[2] + proj * ab[2],
                ];
                if dist_sq_oklab(c, perp_pt) <= 0.12 * ab_sq {
                    return true;
                }
            }
        }
    }
    false
}

/// Classifies every pixel into `FlatInterior` or `Transition` with alpha and typography awareness.
pub fn classify(lab: &[[f32; 3]], alpha: &AlphaMap, width: usize, height: usize) -> GradientMap {
    let total = width * height;
    let edge_sq = BASE_GRAD_THRESHOLD * BASE_GRAD_THRESHOLD;
    let strokes = stroke::protect_strokes(lab, alpha, width, height);

    let mut magnitudes = Vec::with_capacity(total);
    let mut normals = Vec::with_capacity(total);
    let mut kinds = Vec::with_capacity(total);
    let mut opaque_mags = Vec::new();
    let mut flat_count = 0_usize;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let xi = x as isize;
            let yi = y as isize;
            let (mag, normal) = sobel(lab, xi, yi, width, height);
            magnitudes.push(mag);
            normals.push(normal);

            if alpha.states[idx] != AlphaState::Opaque {
                kinds.push(PixelKind::Transition);
                continue;
            }
            opaque_mags.push(mag);

            let is_stroke = strokes.thin_strokes[idx] || strokes.protected_valleys[idx];
            let weak_ripple = !is_stroke && is_ridge_or_valley(lab, xi, yi, width, height, edge_sq);
            let kind = if !is_stroke
                && (weak_ripple || is_aa_ramp(lab, xi, yi, width, height, normal, mag))
            {
                PixelKind::Transition
            } else {
                flat_count += 1;
                PixelKind::FlatInterior
            };
            kinds.push(kind);
        }
    }

    let opaque_total = opaque_mags.len();
    if opaque_total > 0 && flat_count * 100 < opaque_total * MIN_INTERIOR_PERCENT {
        opaque_mags.sort_by(f32::total_cmp);
        let pct_idx = (opaque_total * FALLBACK_PERCENTILE / 100).min(opaque_total - 1);
        let adaptive_thresh = opaque_mags[pct_idx].max(BASE_GRAD_THRESHOLD);
        for (idx, ((kind, &mag), &a_state)) in kinds
            .iter_mut()
            .zip(magnitudes.iter())
            .zip(alpha.states.iter())
            .enumerate()
        {
            if a_state != AlphaState::Opaque {
                *kind = PixelKind::Transition;
                continue;
            }
            let protected = strokes.thin_strokes[idx] || strokes.protected_valleys[idx];
            *kind = if protected || mag <= adaptive_thresh {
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
