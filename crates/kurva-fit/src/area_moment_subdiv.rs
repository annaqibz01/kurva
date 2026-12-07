//! Raph Levien `kurbo`-style area-moment adaptive $O(n^{-6})$ subdivision.

use kurva_types::{BezierSegment, Point2D};

use crate::area_moment_math::{
    max_span_error, rotate_vec, solve_area_moment_cubic, SpanMomentPrefix,
};
use crate::simvc::MAX_HANDLE_RATIO;
use crate::vec2::{add, mul, norm, sub, unit};

/// Fit a smooth polyline span `[0..n]` via `kurbo` area-moment $O(n^{-6})$ adaptive subdivision.
pub(crate) fn fit_span_area_moment(
    pts: &[Point2D<f64>],
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
    eps: f64,
) -> Vec<BezierSegment> {
    if pts.len() < 2 {
        return Vec::new();
    }
    if pts.len() == 2 {
        let chord = sub(pts[1], pts[0]);
        return vec![BezierSegment {
            p0: pts[0],
            p1: add(pts[0], mul(chord, 1.0 / 3.0)),
            p2: add(pts[0], mul(chord, 2.0 / 3.0)),
            p3: pts[1],
        }];
    }
    let prefix = SpanMomentPrefix::new(pts);
    let mut out = Vec::new();
    subdivide_recursive(
        pts,
        &prefix,
        0,
        pts.len() - 1,
        start_tan,
        end_tan,
        eps,
        &mut out,
        0,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn subdivide_recursive(
    pts: &[Point2D<f64>],
    prefix: &SpanMomentPrefix,
    i: usize,
    j: usize,
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
    eps: f64,
    out: &mut Vec<BezierSegment>,
    depth: usize,
) {
    let t0_init = start_tan.unwrap_or_else(|| estimate_vertex_tangent(pts, i));
    let t1_init = end_tan.unwrap_or_else(|| estimate_vertex_tangent(pts, j));
    let (area, mx) = prefix.local_area_and_x_moment(i, j);
    let (mut seg, mut arm_ratio) =
        solve_area_moment_cubic(pts[i], pts[j], t0_init, t1_init, area, mx);
    if j <= i + 1 || depth >= 10 {
        out.push(seg);
        return;
    }

    let (mut max_err, mut worst_k) = max_span_error(&pts[i..=j], &seg);
    if max_err > eps && (start_tan.is_none() || end_tan.is_none()) {
        let mut best_t0 = t0_init;
        let mut best_t1 = t1_init;
        for &step in &[0.18_f64, 0.07] {
            if start_tan.is_none() {
                for &ang in &[-step, step] {
                    let cand_t0 = rotate_vec(best_t0, ang);
                    let (c_seg, c_arm) =
                        solve_area_moment_cubic(pts[i], pts[j], cand_t0, best_t1, area, mx);
                    let (c_err, c_k) = max_span_error(&pts[i..=j], &c_seg);
                    if c_err < max_err {
                        max_err = c_err;
                        worst_k = c_k;
                        seg = c_seg;
                        arm_ratio = c_arm;
                        best_t0 = cand_t0;
                    }
                }
            }
            if end_tan.is_none() {
                for &ang in &[-step, step] {
                    let cand_t1 = rotate_vec(best_t1, ang);
                    let (c_seg, c_arm) =
                        solve_area_moment_cubic(pts[i], pts[j], best_t0, cand_t1, area, mx);
                    let (c_err, c_k) = max_span_error(&pts[i..=j], &c_seg);
                    if c_err < max_err {
                        max_err = c_err;
                        worst_k = c_k;
                        seg = c_seg;
                        arm_ratio = c_arm;
                        best_t1 = cand_t1;
                    }
                }
            }
        }
    }

    let arm_penalty = if arm_ratio > MAX_HANDLE_RATIO {
        1.0 + 4.0 * (arm_ratio - MAX_HANDLE_RATIO)
    } else {
        1.0
    };
    if max_err * arm_penalty <= eps * 1.15 {
        out.push(seg);
        return;
    }

    let split_k = (i + worst_k).clamp(i + 1, j - 1);
    let mid_tan = Some(estimate_vertex_tangent(pts, split_k));
    subdivide_recursive(
        pts,
        prefix,
        i,
        split_k,
        start_tan,
        mid_tan,
        eps,
        out,
        depth + 1,
    );
    subdivide_recursive(
        pts,
        prefix,
        split_k,
        j,
        mid_tan,
        end_tan,
        eps,
        out,
        depth + 1,
    );
}

/// Equi-error subdivision helper for high-precision mode: balances max error across knots.
#[allow(dead_code)]
pub(crate) fn equi_error_subdivide(
    pts: &[Point2D<f64>],
    knots: &mut [usize],
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
) -> Vec<BezierSegment> {
    let prefix = SpanMomentPrefix::new(pts);
    for _ in 0..3 {
        let mut errs = Vec::with_capacity(knots.len().saturating_sub(1));
        for w in knots.windows(2) {
            let (i, j) = (w[0], w[1]);
            let t0 = if i == 0 { start_tan } else { None }
                .unwrap_or_else(|| estimate_vertex_tangent(pts, i));
            let t1 = if j + 1 == pts.len() { end_tan } else { None }
                .unwrap_or_else(|| estimate_vertex_tangent(pts, j));
            let (area, mx) = prefix.local_area_and_x_moment(i, j);
            let (seg, _) = solve_area_moment_cubic(pts[i], pts[j], t0, t1, area, mx);
            errs.push(max_span_error(&pts[i..=j], &seg).0);
        }
        let mut moved = false;
        for idx in 1..knots.len().saturating_sub(1) {
            if errs[idx - 1] > errs[idx] * 1.35 && knots[idx] > knots[idx - 1] + 2 {
                knots[idx] -= 1;
                moved = true;
            } else if errs[idx] > errs[idx - 1] * 1.35 && knots[idx] + 2 < knots[idx + 1] {
                knots[idx] += 1;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    knots
        .windows(2)
        .map(|w| {
            let (i, j) = (w[0], w[1]);
            let t0 = if i == 0 { start_tan } else { None }
                .unwrap_or_else(|| estimate_vertex_tangent(pts, i));
            let t1 = if j + 1 == pts.len() { end_tan } else { None }
                .unwrap_or_else(|| estimate_vertex_tangent(pts, j));
            let (area, mx) = prefix.local_area_and_x_moment(i, j);
            solve_area_moment_cubic(pts[i], pts[j], t0, t1, area, mx).0
        })
        .collect()
}

pub(crate) fn estimate_vertex_tangent(pts: &[Point2D<f64>], idx: usize) -> Point2D<f64> {
    let n = pts.len();
    if n < 2 {
        return Point2D::new(1.0, 0.0);
    }
    if idx == 0 {
        let d0 = sub(pts[1], pts[0]);
        if n >= 3 && norm(d0) < 2.5 {
            let d02 = sub(pts[2], pts[0]);
            if let Some(u) = unit(add(mul(d0, 2.0), d02)) {
                return u;
            }
        }
        return unit(d0).unwrap_or(Point2D::new(1.0, 0.0));
    }
    if idx + 1 >= n {
        let d0 = sub(pts[n - 1], pts[n - 2]);
        if n >= 3 && norm(d0) < 2.5 {
            let d02 = sub(pts[n - 1], pts[n - 3]);
            if let Some(u) = unit(add(mul(d0, 2.0), d02)) {
                return u;
            }
        }
        return unit(d0).unwrap_or(Point2D::new(1.0, 0.0));
    }
    let d0 = sub(pts[idx], pts[idx - 1]);
    let d1 = sub(pts[idx + 1], pts[idx]);
    let (Some(u0), Some(u1)) = (unit(d0), unit(d1)) else {
        return unit(sub(pts[idx + 1], pts[idx - 1])).unwrap_or(Point2D::new(1.0, 0.0));
    };
    unit(add(u0, u1))
        .or_else(|| unit(sub(pts[idx + 1], pts[idx - 1])))
        .unwrap_or(Point2D::new(1.0, 0.0))
}
