//! Closed-form Green's Theorem analytical pixel-coverage integrator.
//!
//! Computes exact box-filtered coverage over unit pixel cells `[px, px + 1] x [py, py + 1]`
//! via the boundary line integral `integral of x dy` with right-wall closure at `x = px + 1`.

use kurva_types::{BezierSegment, Point2D, VectorPath};

use crate::EvalError;

/// Default adaptive de Casteljau flatness tolerance in pixels.
pub const DEFAULT_FLATNESS_TOL: f64 = 0.01;
/// Hard recursion cap per CWE-835 to bound subdivision depth.
pub const MAX_SUBDIV_DEPTH: u8 = 10;

/// Oriented line segment `(start, end)` in pixel coordinates.
pub type LineSeg = (Point2D<f64>, Point2D<f64>);

fn is_finite_point(p: Point2D<f64>) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

fn midpoint(a: Point2D<f64>, b: Point2D<f64>) -> Point2D<f64> {
    Point2D::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
}

fn cubic_flatness_error(seg: &BezierSegment) -> f64 {
    let dx = seg.p3.x - seg.p0.x;
    let dy = seg.p3.y - seg.p0.y;
    let chord_sq = dx * dx + dy * dy;
    if chord_sq <= 1.0e-18 {
        let d1 = seg.p0.distance(seg.p1);
        let d2 = seg.p0.distance(seg.p2);
        return d1.max(d2);
    }
    let inv_len = 1.0 / chord_sq.sqrt();
    let c1 = ((seg.p1.x - seg.p0.x) * dy - (seg.p1.y - seg.p0.y) * dx).abs() * inv_len;
    let c2 = ((seg.p2.x - seg.p0.x) * dy - (seg.p2.y - seg.p0.y) * dx).abs() * inv_len;
    c1.max(c2)
}

pub(crate) fn subdivide_cubic(
    seg: &BezierSegment,
    tol: f64,
    depth: u8,
    out: &mut Vec<LineSeg>,
) -> Result<(), EvalError> {
    if !is_finite_point(seg.p0)
        || !is_finite_point(seg.p1)
        || !is_finite_point(seg.p2)
        || !is_finite_point(seg.p3)
    {
        return Err(EvalError::NonFiniteCoordinate);
    }
    if depth >= MAX_SUBDIV_DEPTH || cubic_flatness_error(seg) <= tol {
        if (seg.p3.x - seg.p0.x).abs() > 1.0e-12 || (seg.p3.y - seg.p0.y).abs() > 1.0e-12 {
            out.push((seg.p0, seg.p3));
        }
        return Ok(());
    }
    let q0 = midpoint(seg.p0, seg.p1);
    let q1 = midpoint(seg.p1, seg.p2);
    let q2 = midpoint(seg.p2, seg.p3);
    let r0 = midpoint(q0, q1);
    let r1 = midpoint(q1, q2);
    let s = midpoint(r0, r1);
    let left = BezierSegment {
        p0: seg.p0,
        p1: q0,
        p2: r0,
        p3: s,
    };
    let right = BezierSegment {
        p0: s,
        p1: r1,
        p2: q2,
        p3: seg.p3,
    };
    subdivide_cubic(&left, tol, depth + 1, out)?;
    subdivide_cubic(&right, tol, depth + 1, out)
}

/// Flattens a quadratic Bezier `(p0, p1, p2)` into oriented line segments.
pub fn flatten_quadratic_bezier(
    p0: Point2D<f64>,
    p1: Point2D<f64>,
    p2: Point2D<f64>,
    tol: f64,
    out: &mut Vec<LineSeg>,
) -> Result<(), EvalError> {
    let c1 = Point2D::new(
        p0.x + (2.0 / 3.0) * (p1.x - p0.x),
        p0.y + (2.0 / 3.0) * (p1.y - p0.y),
    );
    let c2 = Point2D::new(
        p2.x + (2.0 / 3.0) * (p1.x - p2.x),
        p2.y + (2.0 / 3.0) * (p1.y - p2.y),
    );
    let cubic = BezierSegment {
        p0,
        p1: c1,
        p2: c2,
        p3: p2,
    };
    subdivide_cubic(&cubic, tol, 0, out)
}

/// Flattens a [`VectorPath`] into oriented line segments, closing the loop if `is_closed`.
pub fn flatten_vector_path(path: &VectorPath, tol: f64) -> Result<Vec<LineSeg>, EvalError> {
    let mut segs = Vec::with_capacity(path.segments.len() * 4);
    for seg in &path.segments {
        subdivide_cubic(seg, tol, 0, &mut segs)?;
    }
    if path.is_closed {
        if let (Some(first), Some(last)) = (path.segments.first(), path.segments.last()) {
            if !is_finite_point(first.p0) || !is_finite_point(last.p3) {
                return Err(EvalError::NonFiniteCoordinate);
            }
            if last.p3.distance(first.p0) > 1.0e-12 {
                segs.push((last.p3, first.p0));
            }
        }
    }
    Ok(segs)
}

/// Computes the signed Green's Theorem contribution `integral of clamp(x, 0, 1) dy`
/// of one oriented segment `(a, b)` over the unit cell `[px, px + 1.0] x [py, py + 1.0]`.
pub fn segment_box_integral(a: Point2D<f64>, b: Point2D<f64>, px: f64, py: f64) -> f64 {
    if !is_finite_point(a) || !is_finite_point(b) || !px.is_finite() || !py.is_finite() {
        return 0.0;
    }
    let x0 = a.x - px;
    let y0 = a.y - py;
    let x1 = b.x - px;
    let y1 = b.y - py;

    if (y0 <= 0.0 && y1 <= 0.0) || (y0 >= 1.0 && y1 >= 1.0) {
        return 0.0;
    }
    let dy_full = y1 - y0;
    if dy_full.abs() < 1.0e-15 {
        return 0.0;
    }

    let t_low = if y0 < y1 {
        ((0.0 - y0) / dy_full).clamp(0.0, 1.0)
    } else {
        ((1.0 - y0) / dy_full).clamp(0.0, 1.0)
    };
    let t_high = if y0 < y1 {
        ((1.0 - y0) / dy_full).clamp(0.0, 1.0)
    } else {
        ((0.0 - y0) / dy_full).clamp(0.0, 1.0)
    };
    let t_start = t_low.min(t_high);
    let t_end = t_low.max(t_high);
    if t_end <= t_start {
        return 0.0;
    }

    let ax = x0 + (x1 - x0) * t_start;
    let ay = (y0 + dy_full * t_start).clamp(0.0, 1.0);
    let bx = x0 + (x1 - x0) * t_end;
    let by = (y0 + dy_full * t_end).clamp(0.0, 1.0);

    let dx = bx - ax;
    if dx.abs() < 1.0e-15 {
        return ax.clamp(0.0, 1.0) * (by - ay);
    }

    let mut splits = [0.0_f64, 1.0, -1.0, -1.0];
    let mut count = 2_usize;
    let s_zero = -ax / dx;
    if s_zero > 1.0e-12 && s_zero < 1.0 - 1.0e-12 {
        splits[count] = s_zero;
        count += 1;
    }
    let s_one = (1.0 - ax) / dx;
    if s_one > 1.0e-12 && s_one < 1.0 - 1.0e-12 {
        splits[count] = s_one;
        count += 1;
    }
    splits[..count].sort_by(|u, v| u.total_cmp(v));

    let mut sum = 0.0_f64;
    for pair in splits[..count].windows(2) {
        let s0 = pair[0];
        let s1 = pair[1];
        let xa = ax + dx * s0;
        let xb = ax + dx * s1;
        let ya = ay + (by - ay) * s0;
        let yb = ay + (by - ay) * s1;
        let x_mid = (0.5 * (xa + xb)).clamp(0.0, 1.0);
        sum += x_mid * (yb - ya);
    }
    sum
}

/// Returns the signed enclosed area of `segments` inside `[px, px + 1] x [py, py + 1]`.
pub fn signed_cell_area(segments: &[LineSeg], px: usize, py: usize) -> f64 {
    let fx = px as f64;
    let fy = py as f64;
    let mut total = 0.0_f64;
    for &(a, b) in segments {
        total += segment_box_integral(a, b, fx, fy);
    }
    total
}

/// Returns unsigned analytical pixel coverage in `[0.0, 1.0]` for cell `(px, py)`.
pub fn cell_coverage(segments: &[LineSeg], px: usize, py: usize) -> f64 {
    signed_cell_area(segments, px, py).abs().clamp(0.0, 1.0)
}
