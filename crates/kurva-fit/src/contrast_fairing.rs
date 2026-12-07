//! Contrast-adaptive spline curvature fairing for low-contrast shading boundaries.

use kurva_types::{BezierSegment, ColorRgb, GraphChain, Point2D, VectorGraph};

use crate::bezigon_energy::prior_energy_pair_weighted;

const LOW_CONTRAST_LIMIT: f64 = 0.35;
const MAX_KNOT_DRIFT: f64 = 0.35;
const FAIRING_SWEEPS: usize = 2;
const G1_COS_THRESHOLD: f64 = 0.90;
const EPS: f64 = 1.0e-9;

#[inline]
fn srgb_to_linear(c: u8) -> f64 {
    let v = f64::from(c) / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(crate) fn oklab_luminance(rgb: ColorRgb) -> f64 {
    let r = srgb_to_linear(rgb.r);
    let g = srgb_to_linear(rgb.g);
    let b = srgb_to_linear(rgb.b);
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s
}

/// Computes boundary Oklab luminance contrast `delta_L` between the two regions
/// separated by `chain`. Exterior boundaries default to `1.0` (high contrast).
pub(crate) fn chain_delta_l(graph: &VectorGraph, chain: &GraphChain) -> f64 {
    let (Some(l_id), Some(r_id)) = (chain.left_region, chain.right_region) else {
        return 1.0;
    };
    let (Some(lr), Some(rr)) = (graph.regions.get(l_id), graph.regions.get(r_id)) else {
        return 1.0;
    };
    (oklab_luminance(lr.color) - oklab_luminance(rr.color)).abs()
}

/// Returns `true` when boundary contrast `delta_L > 0.35`, gating iterative
/// 10-DOF Green's theorem coverage optimization to high-contrast ink boundaries.
pub(crate) fn should_run_greens_opt(delta_l: f64) -> bool {
    delta_l.is_finite() && delta_l > LOW_CONTRAST_LIMIT
}

/// Smoothly modulates curvature fairness weight by boundary contrast `delta_L`:
/// `1.8x-2.5x` on low-contrast interior shading (`delta_L <= 0.35`), decaying
/// smoothly to `1.0x` on high-contrast ink boundaries (`delta_L >= 0.50`).
pub(crate) fn fairness_multiplier(delta_l: f64) -> f64 {
    if !delta_l.is_finite() || delta_l >= 0.50 {
        return 1.0;
    }
    if delta_l <= 0.20 {
        return 2.5;
    }
    if delta_l <= LOW_CONTRAST_LIMIT {
        let t = (delta_l - 0.20) / (LOW_CONTRAST_LIMIT - 0.20);
        let s = t * t * (3.0 - 2.0 * t);
        return 2.5 - 0.7 * s;
    }
    let t = (delta_l - LOW_CONTRAST_LIMIT) / (0.50 - LOW_CONTRAST_LIMIT);
    let s = t * t * (3.0 - 2.0 * t);
    1.8 - 0.8 * s
}

/// Discrete curvature roughness metric (sum of cubic second-difference energy).
#[allow(dead_code)]
pub(crate) fn discrete_curvature_roughness(segments: &[BezierSegment]) -> f64 {
    segments.iter().map(seg_second_diff).sum()
}

#[inline]
fn seg_second_diff(seg: &BezierSegment) -> f64 {
    let d1x = seg.p0.x - 2.0 * seg.p1.x + seg.p2.x;
    let d1y = seg.p0.y - 2.0 * seg.p1.y + seg.p2.y;
    let d2x = seg.p1.x - 2.0 * seg.p2.x + seg.p3.x;
    let d2y = seg.p1.y - 2.0 * seg.p2.y + seg.p3.y;
    d1x * d1x + d1y * d1y + d2x * d2x + d2y * d2y
}

/// Applies contrast-adaptive spline fairing to low-contrast (`delta_L <= 0.35`)
/// chains in `graph` while preserving watertight endpoints and sharp cusps.
pub(crate) fn fair_low_contrast_chains(graph: &mut VectorGraph) {
    let deltas: Vec<f64> = graph
        .chains
        .iter()
        .map(|c| chain_delta_l(graph, c))
        .collect();

    for (c_idx, chain) in graph.chains.iter_mut().enumerate() {
        let delta_l = deltas[c_idx];
        if !delta_l.is_finite()
            || delta_l > LOW_CONTRAST_LIMIT
            || !chain.primitives.is_empty()
            || chain.segments.len() < 2
        {
            continue;
        }
        let mult = fairness_multiplier(delta_l);
        let orig_knots: Vec<Point2D<f64>> = chain.segments.iter().map(|s| s.p0).collect();
        fair_chain_segments(&mut chain.segments, &orig_knots, mult);
    }
}

fn is_canonical_segs(segments: &[BezierSegment]) -> bool {
    let Some(first) = segments.first() else {
        return true;
    };
    let Some(last) = segments.last() else {
        return true;
    };
    (first.p0.x, first.p0.y) <= (last.p3.x, last.p3.y)
}

fn fair_chain_segments(segments: &mut [BezierSegment], orig_knots: &[Point2D<f64>], mult: f64) {
    let m = segments.len();
    if m < 2 || orig_knots.len() != m {
        return;
    }
    let flipped = !is_canonical_segs(segments);
    let mut work: Vec<BezierSegment> = if flipped {
        segments
            .iter()
            .rev()
            .copied()
            .map(crate::curve::reverse_segment)
            .collect()
    } else {
        segments.to_vec()
    };
    let orig_k: Vec<Point2D<f64>> = work.iter().map(|s| s.p0).collect();
    let alpha = (0.22 * ((mult - 1.0) / 1.5)).clamp(0.05, 0.25);

    for _ in 0..FAIRING_SWEEPS {
        let snap = work.clone();
        for k in 1..m {
            let a = snap[k - 1];
            let b = snap[k];
            if !is_g1_smooth(&a, &b) {
                continue;
            }
            let mid = Point2D::new(0.5 * (a.p0.x + b.p3.x), 0.5 * (a.p0.y + b.p3.y));
            let target_knot = Point2D::new(
                a.p3.x + alpha * (mid.x - a.p3.x),
                a.p3.y + alpha * (mid.y - a.p3.y),
            );
            let new_knot = clamp_drift(orig_k[k], target_knot, MAX_KNOT_DRIFT);
            let (na, nb) = relax_pair_handles(a, b, new_knot, alpha);

            if prior_energy_pair_weighted(&na, &nb, mult).is_none() {
                continue;
            }
            let old_rough = seg_second_diff(&work[k - 1]) + seg_second_diff(&work[k]);
            let new_rough = seg_second_diff(&na) + seg_second_diff(&nb);
            if new_rough < old_rough {
                work[k - 1].p2 = na.p2;
                work[k - 1].p3 = new_knot;
                work[k].p0 = new_knot;
                work[k].p1 = nb.p1;
            }
        }
    }

    if flipped {
        for (dst, src) in segments
            .iter_mut()
            .zip(work.into_iter().rev().map(crate::curve::reverse_segment))
        {
            *dst = src;
        }
    } else {
        segments.copy_from_slice(&work);
    }
}

fn is_g1_smooth(a: &BezierSegment, b: &BezierSegment) -> bool {
    let t1x = a.p3.x - a.p2.x;
    let t1y = a.p3.y - a.p2.y;
    let t2x = b.p1.x - b.p0.x;
    let t2y = b.p1.y - b.p0.y;
    let l1 = (t1x * t1x + t1y * t1y).sqrt();
    let l2 = (t2x * t2x + t2y * t2y).sqrt();
    if l1 <= EPS || l2 <= EPS {
        return false;
    }
    let dot = (t1x * t2x + t1y * t2y) / (l1 * l2);
    dot >= G1_COS_THRESHOLD
}

fn relax_pair_handles(
    a: BezierSegment,
    b: BezierSegment,
    new_knot: Point2D<f64>,
    alpha: f64,
) -> (BezierSegment, BezierSegment) {
    let dx = b.p3.x - a.p0.x;
    let dy = b.p3.y - a.p0.y;
    let chord = (dx * dx + dy * dy).sqrt();
    if chord <= EPS {
        return (a, b);
    }
    let ux = dx / chord;
    let uy = dy / chord;

    let h1 = a.p3.distance(a.p2);
    let h2 = b.p0.distance(b.p1);
    let h_avg = 0.5 * (h1 + h2);
    let nh1 = h1 + alpha * (h_avg - h1);
    let nh2 = h2 + alpha * (h_avg - h2);

    let mut na = a;
    let mut nb = b;
    na.p3 = new_knot;
    nb.p0 = new_knot;
    na.p2 = Point2D::new(new_knot.x - nh1 * ux, new_knot.y - nh1 * uy);
    nb.p1 = Point2D::new(new_knot.x + nh2 * ux, new_knot.y + nh2 * uy);
    (na, nb)
}

fn clamp_drift(orig: Point2D<f64>, candidate: Point2D<f64>, max_drift: f64) -> Point2D<f64> {
    let dx = candidate.x - orig.x;
    let dy = candidate.y - orig.y;
    let dist = (dx * dx + dy * dy).sqrt();
    if !dist.is_finite() || dist <= max_drift {
        return candidate;
    }
    let scale = max_drift / dist;
    Point2D::new(orig.x + dx * scale, orig.y + dy * scale)
}
