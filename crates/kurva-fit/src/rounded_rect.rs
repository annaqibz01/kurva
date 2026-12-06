//! Rounded-rectangle primitive detector and canonical 8-segment emitter.

use crate::decompose::{collinear_cubic, find_straight_runs};
use crate::vec2::{add, cross, dot, mul, norm, perp, sub, unit};
use kurva_types::{BezierSegment, Point2D};

const KAPPA: f64 = 0.552_284_749_830_793_6; // 4 * (sqrt(2) - 1) / 3
const ORTHO_SIN_TOL: f64 = 0.043_62; // sin(2.5 deg)

/// Detects a closed rounded rectangle (4 mutually orthogonal straight runs + 4 convex
/// quarter-circle corners of consistent radius `r > 0`) and emits 8 canonical segments.
pub fn fit_rounded_rect(ring: &[Point2D<f64>], eps: f64) -> Option<Vec<BezierSegment>> {
    if !eps.is_finite() || eps <= 0.0 || ring.len() < 12 {
        return None;
    }
    let distinct = strip_closing(ring);
    if distinct.len() < 12 {
        return None;
    }
    let rotated = rotate_to_sharpest_turn(distinct);
    let runs = find_straight_runs(&rotated, eps);
    if runs.len() != 4 {
        return None;
    }

    let dirs = check_orthogonal_runs(&rotated, &runs)?;
    let u = unit(sub(dirs[0], dirs[2]))?;
    let mut v = perp(u);
    if dot(v, dirs[1]) < 0.0 {
        v = mul(v, -1.0);
    }

    let v0 = mean_proj(&rotated[runs[0].0..=runs[0].1], v);
    let v2 = mean_proj(&rotated[runs[2].0..=runs[2].1], v);
    let u1 = mean_proj(&rotated[runs[1].0..=runs[1].1], u);
    let u3 = mean_proj(&rotated[runs[3].0..=runs[3].1], u);
    let (u_min, u_max) = (u1.min(u3), u1.max(u3));
    let (v_min, v_max) = (v0.min(v2), v0.max(v2));
    if u_max - u_min < 2.0 || v_max - v_min < 2.0 {
        return None;
    }

    let r = estimate_corner_radius(&rotated, &runs, u, v, (u_min, u_max, v_min, v_max), eps)?;
    let max_dev = max_primitive_deviation(&rotated, u, v, (u_min, u_max, v_min, v_max), r);
    if !max_dev.is_finite() || max_dev > eps {
        return None;
    }

    Some(emit_rounded_rect(u, v, (u_min, u_max, v_min, v_max), r))
}

fn strip_closing(ring: &[Point2D<f64>]) -> &[Point2D<f64>] {
    if ring.len() >= 2 && norm(sub(ring[0], ring[ring.len() - 1])) <= 1e-9 {
        &ring[..ring.len() - 1]
    } else {
        ring
    }
}

fn rotate_to_sharpest_turn(pts: &[Point2D<f64>]) -> Vec<Point2D<f64>> {
    let n = pts.len();
    let mut best = (0_usize, f64::INFINITY);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        if let (Some(a), Some(b)) = (unit(sub(curr, prev)), unit(sub(next, curr))) {
            let d = dot(a, b);
            if d < best.1 {
                best = (i, d);
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&pts[best.0..]);
    out.extend_from_slice(&pts[..best.0]);
    out
}

fn check_orthogonal_runs(
    pts: &[Point2D<f64>],
    runs: &[(usize, usize)],
) -> Option<[Point2D<f64>; 4]> {
    let mut dirs = [Point2D::new(0.0, 0.0); 4];
    for (i, &(a, b)) in runs.iter().enumerate() {
        dirs[i] = unit(sub(pts[b], pts[a]))?;
    }
    let sign0 = cross(dirs[0], dirs[1]);
    if sign0.abs() < 0.99 {
        return None;
    }
    for i in 0..4 {
        let next = (i + 1) % 4;
        if dot(dirs[i], dirs[next]).abs() > ORTHO_SIN_TOL {
            return None;
        }
        let c = cross(dirs[i], dirs[next]);
        if c * sign0 <= 0.0 || c.abs() < 0.99 {
            return None;
        }
    }
    Some(dirs)
}

fn mean_proj(pts: &[Point2D<f64>], axis: Point2D<f64>) -> f64 {
    pts.iter().map(|&p| dot(p, axis)).sum::<f64>() / pts.len() as f64
}

fn estimate_corner_radius(
    pts: &[Point2D<f64>],
    runs: &[(usize, usize)],
    u: Point2D<f64>,
    v: Point2D<f64>,
    bounds: (f64, f64, f64, f64),
    eps: f64,
) -> Option<f64> {
    let (u_min, u_max, v_min, v_max) = bounds;
    let mut corner_rs = Vec::with_capacity(4);
    let mut all_rs = Vec::new();
    let n = pts.len();
    for i in 0..4 {
        let start = (runs[i].1 + 1) % n;
        let end = runs[(i + 1) % 4].0;
        let mut pts_corner = Vec::new();
        let mut idx = start;
        while idx != end {
            pts_corner.push(pts[idx]);
            idx = (idx + 1) % n;
        }
        if pts_corner.is_empty() {
            return None;
        }
        let mid = pts_corner[pts_corner.len() / 2];
        let (mu, mv) = (dot(mid, u), dot(mid, v));
        let cu = if (mu - u_min).abs() < (u_max - mu).abs() {
            u_min
        } else {
            u_max
        };
        let cv = if (mv - v_min).abs() < (v_max - mv).abs() {
            v_min
        } else {
            v_max
        };
        let mut local = Vec::with_capacity(pts_corner.len());
        for p in pts_corner {
            let du = (dot(p, u) - cu).abs();
            let dv = (dot(p, v) - cv).abs();
            let r = du + dv + (2.0 * du * dv).sqrt();
            if r.is_finite() {
                local.push(r);
                all_rs.push(r);
            }
        }
        if local.is_empty() {
            return None;
        }
        corner_rs.push(local.iter().sum::<f64>() / local.len() as f64);
    }
    let r_mean = all_rs.iter().sum::<f64>() / all_rs.len() as f64;
    let r_min = corner_rs.iter().copied().fold(f64::INFINITY, f64::min);
    let r_max = corner_rs.iter().copied().fold(0.0_f64, f64::max);
    let half_min = 0.5 * (u_max - u_min).min(v_max - v_min);
    if !r_mean.is_finite() || r_mean <= 0.5 || r_mean > half_min + 1e-6 {
        return None;
    }
    if r_max - r_min > (2.0 * eps).max(0.75) {
        return None;
    }
    Some(r_mean.min(half_min))
}

fn max_primitive_deviation(
    pts: &[Point2D<f64>],
    u: Point2D<f64>,
    v: Point2D<f64>,
    bounds: (f64, f64, f64, f64),
    r: f64,
) -> f64 {
    let (u_min, u_max, v_min, v_max) = bounds;
    let (cu, cv) = (0.5 * (u_min + u_max), 0.5 * (v_min + v_max));
    let (hu, hv) = (0.5 * (u_max - u_min) - r, 0.5 * (v_max - v_min) - r);
    let mut max_dev = 0.0_f64;
    for &p in pts {
        let qu = (dot(p, u) - cu).abs() - hu;
        let qv = (dot(p, v) - cv).abs() - hv;
        let sdf = qu.max(0.0).hypot(qv.max(0.0)) + qu.max(qv).min(0.0) - r;
        max_dev = max_dev.max(sdf.abs());
    }
    max_dev
}

fn emit_rounded_rect(
    u: Point2D<f64>,
    v: Point2D<f64>,
    bounds: (f64, f64, f64, f64),
    r: f64,
) -> Vec<BezierSegment> {
    let (u_min, u_max, v_min, v_max) = bounds;
    let pt = |pu: f64, pv: f64| add(mul(u, pu), mul(v, pv));
    let raw = [
        (pt(u_min + r, v_min), pt(u_max - r, v_min), None),
        (
            pt(u_max - r, v_min),
            pt(u_max, v_min + r),
            Some((u, mul(v, -1.0))),
        ),
        (pt(u_max, v_min + r), pt(u_max, v_max - r), None),
        (pt(u_max, v_max - r), pt(u_max - r, v_max), Some((v, u))),
        (pt(u_max - r, v_max), pt(u_min + r, v_max), None),
        (
            pt(u_min + r, v_max),
            pt(u_min, v_max - r),
            Some((mul(u, -1.0), v)),
        ),
        (pt(u_min, v_max - r), pt(u_min, v_min + r), None),
        (
            pt(u_min, v_min + r),
            pt(u_min + r, v_min),
            Some((mul(v, -1.0), mul(u, -1.0))),
        ),
    ];
    raw.into_iter()
        .map(|(p0, p3, tangents)| {
            if let Some((t0, t1)) = tangents {
                BezierSegment {
                    p0,
                    p1: add(p0, mul(t0, KAPPA * r)),
                    p2: add(p3, mul(t1, KAPPA * r)),
                    p3,
                }
            } else {
                collinear_cubic(p0, p3)
            }
        })
        .collect()
}
