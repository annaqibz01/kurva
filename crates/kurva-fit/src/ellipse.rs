//! Direct least-squares algebraic ellipse fitting (Halir & Flusser 1998).

use crate::ellipse_math::{
    add_3x3, conic_to_geometric, invert_3x3, mul_3x3, mul_mat_vec, neg_mul_3x3,
    solve_ellipse_eigenvector, transpose_3x3, Mat3,
};
use crate::vec2::{add, mul, norm, sub};
use kurva_types::{BezierSegment, Point2D};

const KAPPA: f64 = 0.552_284_749_830_793_6; // 4 * (sqrt(2) - 1) / 3

/// Fits a rotated ellipse to a closed ring via Halir-Flusser direct least squares.
/// Returns a 4-segment cubic Bezier ellipse if the maximum geometric deviation
/// is within `eps` and the aspect ratio is non-circular (`1.01 <= rx / ry <= 20.0`).
pub fn fit_closed_ellipse(ring: &[Point2D<f64>], eps: f64) -> Option<Vec<BezierSegment>> {
    if !eps.is_finite() || eps <= 0.0 || ring.len() < 8 {
        return None;
    }
    let distinct = strip_closing(ring);
    if distinct.len() < 8 {
        return None;
    }

    let (mx, my, scale) = normalize_stats(distinct)?;
    let (s11, s12, s22) = scatter_blocks(distinct, mx, my, scale);
    let s22_inv = invert_3x3(s22)?;
    let t_mat = neg_mul_3x3(s22_inv, transpose_3x3(s12));
    let s_red = add_3x3(s11, mul_3x3(s12, t_mat));
    let m_mat = [
        [0.5 * s_red[2][0], 0.5 * s_red[2][1], 0.5 * s_red[2][2]],
        [-s_red[1][0], -s_red[1][1], -s_red[1][2]],
        [0.5 * s_red[0][0], 0.5 * s_red[0][1], 0.5 * s_red[0][2]],
    ];

    let a1 = solve_ellipse_eigenvector(m_mat)?;
    let a2 = mul_mat_vec(t_mat, a1);
    let (cx, cy, rx, ry, theta) = conic_to_geometric(a1, a2, mx, my, scale)?;

    let ratio = rx / ry;
    if !ratio.is_finite() || !(1.01..=20.0).contains(&ratio) || ry < 2.0 {
        return None;
    }
    if !covers_all_quadrants(distinct, cx, cy) {
        return None;
    }
    let max_err = max_ellipse_error(distinct, cx, cy, rx, ry, theta);
    if !max_err.is_finite() || max_err > eps {
        return None;
    }

    let ccw = signed_area(distinct) >= 0.0;
    Some(emit_ellipse_segments(cx, cy, rx, ry, theta, ccw))
}

fn strip_closing(ring: &[Point2D<f64>]) -> &[Point2D<f64>] {
    if ring.len() >= 2 && norm(sub(ring[0], ring[ring.len() - 1])) <= 1e-9 {
        &ring[..ring.len() - 1]
    } else {
        ring
    }
}

fn normalize_stats(pts: &[Point2D<f64>]) -> Option<(f64, f64, f64)> {
    let n = pts.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for p in pts {
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        mx += p.x;
        my += p.y;
    }
    mx /= n;
    my /= n;
    let var: f64 = pts
        .iter()
        .map(|p| {
            let (dx, dy) = (p.x - mx, p.y - my);
            dx * dx + dy * dy
        })
        .sum::<f64>()
        / n;
    let scale = var.sqrt();
    if !scale.is_finite() || scale < 2.0 {
        return None;
    }
    Some((mx, my, scale))
}

fn scatter_blocks(pts: &[Point2D<f64>], mx: f64, my: f64, scale: f64) -> (Mat3, Mat3, Mat3) {
    let (mut s11, mut s12, mut s22) = ([[0.0; 3]; 3], [[0.0; 3]; 3], [[0.0; 3]; 3]);
    for p in pts {
        let (u, v) = ((p.x - mx) / scale, (p.y - my) / scale);
        let d1 = [u * u, u * v, v * v];
        let d2 = [u, v, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                s11[i][j] += d1[i] * d1[j];
                s12[i][j] += d1[i] * d2[j];
                s22[i][j] += d2[i] * d2[j];
            }
        }
    }
    (s11, s12, s22)
}

fn covers_all_quadrants(pts: &[Point2D<f64>], cx: f64, cy: f64) -> bool {
    let mut seen = [false; 4];
    for p in pts {
        let q = match (p.x >= cx, p.y >= cy) {
            (true, true) => 0,
            (false, true) => 1,
            (false, false) => 2,
            (true, false) => 3,
        };
        seen[q] = true;
    }
    seen.iter().all(|&s| s)
}

fn max_ellipse_error(pts: &[Point2D<f64>], cx: f64, cy: f64, rx: f64, ry: f64, theta: f64) -> f64 {
    let (ct, st) = (theta.cos(), theta.sin());
    let mut max_err = 0.0_f64;
    for p in pts {
        let (dx, dy) = (p.x - cx, p.y - cy);
        let (lx, ly) = (dx * ct + dy * st, -dx * st + dy * ct);
        let f = (lx / rx).powi(2) + (ly / ry).powi(2) - 1.0;
        let gx = 2.0 * lx / (rx * rx);
        let gy = 2.0 * ly / (ry * ry);
        let g = (gx * gx + gy * gy).sqrt();
        let err = if g > 1e-12 {
            f.abs() / g
        } else {
            f64::INFINITY
        };
        if err > max_err {
            max_err = err;
        }
    }
    max_err
}

fn signed_area(pts: &[Point2D<f64>]) -> f64 {
    let mut area = 0.0;
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        area += a.x * b.y - b.x * a.y;
    }
    0.5 * area
}

fn emit_ellipse_segments(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    theta: f64,
    ccw: bool,
) -> Vec<BezierSegment> {
    let (ct, st) = (theta.cos(), theta.sin());
    let xf = |lx: f64, ly: f64| Point2D::new(cx + lx * ct - ly * st, cy + lx * st + ly * ct);
    let pts = [xf(rx, 0.0), xf(0.0, ry), xf(-rx, 0.0), xf(0.0, -ry)];
    let tans = [
        mul(Point2D::new(-st, ct), KAPPA * ry),
        mul(Point2D::new(-ct, -st), KAPPA * rx),
        mul(Point2D::new(st, -ct), KAPPA * ry),
        mul(Point2D::new(ct, st), KAPPA * rx),
    ];
    let mut segs = Vec::with_capacity(4);
    for i in 0..4 {
        let (p0, p3, t0, t1) = if ccw {
            let j = (i + 1) % 4;
            (pts[i], pts[j], tans[i], tans[j])
        } else {
            let i0 = (4 - i) % 4;
            let i1 = (3 - i) % 4;
            (pts[i0], pts[i1], mul(tans[i0], -1.0), mul(tans[i1], -1.0))
        };
        segs.push(BezierSegment {
            p0,
            p1: add(p0, t0),
            p2: sub(p3, t1),
            p3,
        });
    }
    segs
}
