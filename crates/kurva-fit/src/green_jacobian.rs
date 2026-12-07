//! Exact analytical Green's Theorem clipped pixel coverage and Jacobian.
//!
//! Clips cubic Bezier segments against unit pixel cell walls `[px, px+1] x [py, py+1]`
//! by solving cubic roots on `t in [0, 1]` and integrates exact area partials via
//! 3-point Gauss-Legendre quadrature (exact for degree-5 polynomial integrands).

use kurva_types::{BezierSegment, Point2D};

use crate::green_roots::cubic_roots_unit;

const EPS: f64 = 1.0e-12;
const GL3_NODES: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
const GL3_WEIGHTS: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

/// Exact clipped pixel coverage `A_p` and control-point partial derivatives
/// `[dx0, dy0, dx1, dy1, dx2, dy2, dx3, dy3]` over `[px, px+1] x [py, py+1]`.
pub(crate) fn pixel_coverage_and_jacobian(
    seg: &BezierSegment,
    px: isize,
    py: isize,
    sign: f64,
) -> (f64, [f64; 8]) {
    let (fx0, fy0) = (px as f64, py as f64);
    let (fx1, fy1) = (fx0 + 1.0, fy0 + 1.0);
    let mut ts = [0.0_f64; 14];
    ts[0] = 0.0;
    ts[1] = 1.0;
    let mut len = 2usize;

    for target in [fx0, fx1] {
        for r in cubic_roots_unit(seg.p0.x, seg.p1.x, seg.p2.x, seg.p3.x, target)
            .into_iter()
            .flatten()
        {
            if len < ts.len() {
                ts[len] = r;
                len += 1;
            }
        }
    }
    for target in [fy0, fy1] {
        for r in cubic_roots_unit(seg.p0.y, seg.p1.y, seg.p2.y, seg.p3.y, target)
            .into_iter()
            .flatten()
        {
            if len < ts.len() {
                ts[len] = r;
                len += 1;
            }
        }
    }
    ts[..len].sort_by(|a, b| a.total_cmp(b));

    let (mut area, mut jac) = (0.0, [0.0_f64; 8]);
    for w in ts[..len].windows(2) {
        let (ta, tb) = (w[0], w[1]);
        if tb - ta <= EPS {
            continue;
        }
        let mid = seg.sample(0.5 * (ta + tb));
        if mid.y <= fy0 || mid.y >= fy1 || mid.x >= fx1 {
            continue;
        }
        if mid.x <= fx0 {
            area += sign * (seg.sample(tb).y - seg.sample(ta).y);
            if ta <= EPS {
                jac[1] -= sign;
            }
            if tb >= 1.0 - EPS {
                jac[7] += sign;
            }
            continue;
        }
        if ta <= EPS {
            jac[1] -= sign * (fx1 - seg.p0.x);
        }
        if tb >= 1.0 - EPS {
            jac[7] += sign * (fx1 - seg.p3.x);
        }
        let (half, center) = (0.5 * (tb - ta), 0.5 * (ta + tb));
        for (&xi, &wi) in GL3_NODES.iter().zip(GL3_WEIGHTS.iter()) {
            let t = center + half * xi;
            let w_q = half * wi;
            let (pt, dpt) = eval_pos_and_deriv(seg, t);
            let b = bernstein_basis(t);
            area += sign * w_q * (fx1 - pt.x) * dpt.y;
            for k in 0..4 {
                jac[2 * k] -= sign * w_q * b[k] * dpt.y;
                jac[2 * k + 1] += sign * w_q * b[k] * dpt.x;
            }
        }
    }
    (area, jac)
}

/// Evaluate `A_p` and `dA_p / dP_k` for a cubic segment across all pixels in its
/// bounding box clamped to `[x0, x0 + win_w) x [y0, y0 + win_h)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_cubic_window_jacobian(
    seg: &BezierSegment,
    sign: f64,
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
    d_cov: &mut [[f64; 8]],
) {
    if win_w == 0 || win_h == 0 || !seg_is_finite(seg) {
        return;
    }
    let xs = [seg.p0.x, seg.p1.x, seg.p2.x, seg.p3.x];
    let ys = [seg.p0.y, seg.p1.y, seg.p2.y, seg.p3.y];
    let x_min = xs.into_iter().fold(f64::INFINITY, f64::min).floor() as isize;
    let x_max = xs.into_iter().fold(f64::NEG_INFINITY, f64::max).ceil() as isize;
    let y_min = ys.into_iter().fold(f64::INFINITY, f64::min).floor() as isize;
    let y_max = ys.into_iter().fold(f64::NEG_INFINITY, f64::max).ceil() as isize;

    let py_start = y_min.max(y0 as isize);
    let py_end = (y_max + 1).min((y0 + win_h) as isize);
    let px_start = x_min.max(x0 as isize);
    let px_end_win = (x0 + win_w) as isize;
    let px_active_end = (x_max + 1).min(px_end_win);

    for py in py_start..py_end {
        let (fy0, fy1) = (py as f64, py as f64 + 1.0);
        for px in px_start..px_active_end {
            let (a, j) = pixel_coverage_and_jacobian(seg, px, py, sign);
            let idx = (py as usize - y0) * win_w + (px as usize - x0);
            cov[idx] += a;
            for d in 0..8 {
                d_cov[idx][d] += j[d];
            }
        }
        if px_active_end < px_end_win {
            let mut y_roots = [0.0_f64; 8];
            y_roots[0] = 0.0;
            y_roots[1] = 1.0;
            let mut rlen = 2usize;
            for target in [fy0, fy1] {
                for r in cubic_roots_unit(seg.p0.y, seg.p1.y, seg.p2.y, seg.p3.y, target)
                    .into_iter()
                    .flatten()
                {
                    if rlen < y_roots.len() {
                        y_roots[rlen] = r;
                        rlen += 1;
                    }
                }
            }
            y_roots[..rlen].sort_by(|a, b| a.total_cmp(b));
            let mut row_dy = 0.0;
            for w in y_roots[..rlen].windows(2) {
                let ym = seg.sample(0.5 * (w[0] + w[1])).y;
                if ym > fy0 && ym < fy1 {
                    row_dy += sign * (seg.sample(w[1]).y - seg.sample(w[0]).y);
                }
            }
            if row_dy.abs() > EPS {
                for px in px_active_end.max(x0 as isize)..px_end_win {
                    let idx = (py as usize - y0) * win_w + (px as usize - x0);
                    cov[idx] += row_dy;
                }
            }
        }
    }
}

#[inline]
fn bernstein_basis(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
}

#[inline]
fn eval_pos_and_deriv(seg: &BezierSegment, t: f64) -> (Point2D<f64>, Point2D<f64>) {
    let u = 1.0 - t;
    let dx = 3.0
        * (u * u * (seg.p1.x - seg.p0.x)
            + 2.0 * u * t * (seg.p2.x - seg.p1.x)
            + t * t * (seg.p3.x - seg.p2.x));
    let dy = 3.0
        * (u * u * (seg.p1.y - seg.p0.y)
            + 2.0 * u * t * (seg.p2.y - seg.p1.y)
            + t * t * (seg.p3.y - seg.p2.y));
    (seg.sample(t), Point2D::new(dx, dy))
}

#[inline]
fn seg_is_finite(seg: &BezierSegment) -> bool {
    [seg.p0, seg.p1, seg.p2, seg.p3]
        .iter()
        .all(|p| p.x.is_finite() && p.y.is_finite())
}
