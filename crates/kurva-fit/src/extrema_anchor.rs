//! Horizontal and vertical extrema re-anchoring (12, 3, 6, and 9 o'clock) on smooth cubics.

use kurva_types::{BezierSegment, GraphChain, Point2D, VectorGraph};

use crate::simvc::MAX_HANDLE_RATIO;

/// Minimum chord length (px) to avoid micro-splitting thin 1px strokes and serifs.
const MIN_EXTREMUM_CHORD_PX: f64 = 2.75;
/// Minimum bounding-box minor dimension (px) to avoid over-splitting 1px micro-strokes.
const MIN_EXTREMUM_BBOX_MINOR_PX: f64 = 2.5;
/// Minimum interior parameter margin matching `Extrema Compliance` evaluation.
const T_MIN: f64 = 0.05;
const T_MAX: f64 = 0.95;
const MIN_BULGE_PX: f64 = 0.15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtremumAxis {
    X,
    Y,
}

/// Re-anchor interior horizontal and vertical extrema across all smooth chains in `graph`.
///
/// Preserves `graph.is_pixel_art` and locked analytic primitive chains untouched.
/// Returns `true` if any segment was split or snapped at an extremum.
pub(crate) fn reanchor_graph_extrema(graph: &mut VectorGraph) -> bool {
    if graph.is_pixel_art {
        return false;
    }
    let mut snapped = false;
    for chain in &mut graph.chains {
        if reanchor_chain_extrema(chain) {
            snapped = true;
        }
    }
    snapped
}

/// Split smooth cubic segments in `chain` at interior `dx/dt = 0` and `dy/dt = 0` roots.
pub(crate) fn reanchor_chain_extrema(chain: &mut GraphChain) -> bool {
    if !chain.primitives.is_empty() || chain.segments.is_empty() {
        return false;
    }
    let mut out = Vec::with_capacity(chain.segments.len() * 2);
    let mut snapped = false;
    for &seg in &chain.segments {
        if split_segment_at_extrema(seg, &mut out) {
            snapped = true;
        }
    }
    chain.segments = out;
    snapped
}

/// Split a single cubic Bezier segment at all valid interior X/Y extrema.
pub(crate) fn split_segment_at_extrema(seg: BezierSegment, out: &mut Vec<BezierSegment>) -> bool {
    if seg.p0.distance(seg.p3) < MIN_EXTREMUM_CHORD_PX
        || segment_bbox_minor(&seg) < MIN_EXTREMUM_BBOX_MINOR_PX
        || segment_bulge(&seg) <= MIN_BULGE_PX
    {
        out.push(seg);
        return false;
    }
    let flip = seg
        .p3
        .x
        .total_cmp(&seg.p0.x)
        .then_with(|| seg.p3.y.total_cmp(&seg.p0.y))
        .is_lt();
    let canon = if flip {
        crate::curve::reverse_segment(seg)
    } else {
        seg
    };
    let mut roots = collect_interior_extrema(&canon);
    if roots.is_empty() {
        out.push(seg);
        return false;
    }
    roots.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut tmp = Vec::with_capacity(roots.len() + 1);
    let mut cur = canon;
    let mut t_offset = 0.0_f64;
    let mut snapped = false;
    for (t_orig, axis) in roots {
        let denom = 1.0 - t_offset;
        if denom <= 1.0e-6 {
            break;
        }
        let u = (t_orig - t_offset) / denom;
        if !(T_MIN..=T_MAX).contains(&u) {
            continue;
        }
        let (mut left, mut right) = split_cubic_at(cur, u);
        if left.p0.distance(left.p3) < MIN_EXTREMUM_CHORD_PX
            || right.p0.distance(right.p3) < MIN_EXTREMUM_CHORD_PX
        {
            continue;
        }
        snap_extremum_handles(&mut left, &mut right, axis);
        clamp_aligned_handle(&mut left, false);
        clamp_aligned_handle(&mut right, true);
        tmp.push(left);
        cur = right;
        t_offset = t_orig;
        snapped = true;
    }
    tmp.push(cur);
    if flip {
        out.extend(tmp.into_iter().rev().map(crate::curve::reverse_segment));
    } else {
        out.extend(tmp);
    }
    snapped
}

fn collect_interior_extrema(seg: &BezierSegment) -> Vec<(f64, ExtremumAxis)> {
    let mut roots = Vec::with_capacity(4);
    let ax = seg.p3.x - 3.0 * seg.p2.x + 3.0 * seg.p1.x - seg.p0.x;
    let bx = 2.0 * (seg.p2.x - 2.0 * seg.p1.x + seg.p0.x);
    let cx = seg.p1.x - seg.p0.x;
    solve_quadratic_unit_roots(ax, bx, cx, ExtremumAxis::X, &mut roots);

    let ay = seg.p3.y - 3.0 * seg.p2.y + 3.0 * seg.p1.y - seg.p0.y;
    let by = 2.0 * (seg.p2.y - 2.0 * seg.p1.y + seg.p0.y);
    let cy = seg.p1.y - seg.p0.y;
    solve_quadratic_unit_roots(ay, by, cy, ExtremumAxis::Y, &mut roots);
    roots
}

fn solve_quadratic_unit_roots(
    a: f64,
    b: f64,
    c: f64,
    axis: ExtremumAxis,
    out: &mut Vec<(f64, ExtremumAxis)>,
) {
    let push_if_valid = |t: f64, out: &mut Vec<(f64, ExtremumAxis)>| {
        if t.is_finite() && t > T_MIN && t < T_MAX {
            out.push((t, axis));
        }
    };
    if a.abs() <= 1.0e-9 {
        if b.abs() > 1.0e-9 {
            push_if_valid(-c / b, out);
        }
        return;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return;
    }
    let sd = disc.sqrt();
    let t0 = (-b - sd) / (2.0 * a);
    let t1 = (-b + sd) / (2.0 * a);
    push_if_valid(t0, out);
    if (t1 - t0).abs() > 1.0e-6 {
        push_if_valid(t1, out);
    }
}

/// Exact de Casteljau subdivision of a cubic Bezier at parameter `t`.
#[inline]
pub(crate) fn split_cubic_at(seg: BezierSegment, t: f64) -> (BezierSegment, BezierSegment) {
    let q0 = lerp_pt(seg.p0, seg.p1, t);
    let q1 = lerp_pt(seg.p1, seg.p2, t);
    let q2 = lerp_pt(seg.p2, seg.p3, t);
    let r0 = lerp_pt(q0, q1, t);
    let r1 = lerp_pt(q1, q2, t);
    let mid = lerp_pt(r0, r1, t);
    (
        BezierSegment {
            p0: seg.p0,
            p1: q0,
            p2: r0,
            p3: mid,
        },
        BezierSegment {
            p0: mid,
            p1: r1,
            p2: q2,
            p3: seg.p3,
        },
    )
}

#[inline]
fn lerp_pt(a: Point2D<f64>, b: Point2D<f64>, t: f64) -> Point2D<f64> {
    Point2D::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
fn snap_extremum_handles(left: &mut BezierSegment, right: &mut BezierSegment, axis: ExtremumAxis) {
    match axis {
        ExtremumAxis::X => {
            left.p2.x = left.p3.x;
            right.p1.x = right.p0.x;
        }
        ExtremumAxis::Y => {
            left.p2.y = left.p3.y;
            right.p1.y = right.p0.y;
        }
    }
}

/// Clamp handle arm length to `<= 0.85 * chord` along its snapped direction.
fn clamp_aligned_handle(seg: &mut BezierSegment, is_start: bool) {
    let chord = seg.p0.distance(seg.p3);
    if chord <= 1.0e-6 {
        return;
    }
    let max_len = MAX_HANDLE_RATIO * chord;
    if is_start {
        let (dx, dy) = (seg.p1.x - seg.p0.x, seg.p1.y - seg.p0.y);
        let len = dx.hypot(dy);
        if len > max_len {
            let s = max_len / len;
            seg.p1 = Point2D::new(seg.p0.x + dx * s, seg.p0.y + dy * s);
        }
    } else {
        let (dx, dy) = (seg.p2.x - seg.p3.x, seg.p2.y - seg.p3.y);
        let len = dx.hypot(dy);
        if len > max_len {
            let s = max_len / len;
            seg.p2 = Point2D::new(seg.p3.x + dx * s, seg.p3.y + dy * s);
        }
    }
}

#[inline]
fn segment_bulge(s: &BezierSegment) -> f64 {
    let chord = s.p0.distance(s.p3).max(1.0e-9);
    let b1 = ((s.p1.x - s.p0.x) * (s.p3.y - s.p0.y) - (s.p1.y - s.p0.y) * (s.p3.x - s.p0.x)).abs()
        / chord;
    let b2 = ((s.p2.x - s.p0.x) * (s.p3.y - s.p0.y) - (s.p2.y - s.p0.y) * (s.p3.x - s.p0.x)).abs()
        / chord;
    b1.max(b2)
}

#[inline]
fn segment_bbox_minor(s: &BezierSegment) -> f64 {
    let min_x = s.p0.x.min(s.p1.x).min(s.p2.x).min(s.p3.x);
    let max_x = s.p0.x.max(s.p1.x).max(s.p2.x).max(s.p3.x);
    let min_y = s.p0.y.min(s.p1.y).min(s.p2.y).min(s.p3.y);
    let max_y = s.p0.y.max(s.p1.y).max(s.p2.y).max(s.p3.y);
    (max_x - min_x).min(max_y - min_y)
}
