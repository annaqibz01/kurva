//! Exact analytical Green's Theorem pixel-cell boundary clipping.
//!
//! Integrates `Coverage(x, y) = \oint_{\partial(R \cap P_{xy})} x \, dy` (via
//! right-wall closure `(px + 1 - x_mid) * dy`) over unit pixel squares
//! `[px, px + 1] x [py, py + 1]`, guaranteeing exact partition of unity
//! across shared edges (`Delta_left = -Delta_right`).

use kurva_types::{BezierSegment, Point2D};

const SUBSTEPS: usize = 8;
const EPS: f64 = 1.0e-12;

/// Flatten a cubic Bezier into oriented line segments `(a, b)` using fixed-step
/// deterministic subdivision (`SUBSTEPS = 8`).
pub(crate) fn flatten_cubic(seg: &BezierSegment, out: &mut Vec<(Point2D<f64>, Point2D<f64>)>) {
    if !is_finite(seg.p0) || !is_finite(seg.p1) || !is_finite(seg.p2) || !is_finite(seg.p3) {
        return;
    }
    let mut prev = seg.p0;
    for i in 1..=SUBSTEPS {
        let t = (i as f64) / (SUBSTEPS as f64);
        let cur = seg.sample(t);
        if is_finite(cur) && ((cur.x - prev.x).abs() > EPS || (cur.y - prev.y).abs() > EPS) {
            out.push((prev, cur));
            prev = cur;
        }
    }
}

/// Accumulate signed Green's Theorem coverage contribution of oriented segment `(a, b)`
/// into a dense grid `cov` of size `win_w * win_h` over `(x0..x0+win_w, y0..y0+win_h)`.
pub(crate) fn accumulate_segment_window(
    a: Point2D<f64>,
    b: Point2D<f64>,
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
) {
    if !is_finite(a) || !is_finite(b) || (b.y - a.y).abs() <= EPS || win_w == 0 || win_h == 0 {
        return;
    }
    let y_min = a.y.min(b.y).floor() as isize;
    let y_max = a.y.max(b.y).ceil() as isize;
    let py_start = y_min.max(y0 as isize);
    let py_end = y_max.min((y0 + win_h) as isize);

    for py in py_start..py_end {
        let fy0 = py as f64;
        let fy1 = fy0 + 1.0;
        let Some((ya, yb, xa, xb)) = clip_y(a, b, fy0, fy1) else {
            continue;
        };
        let dy = yb - ya;
        if dy.abs() <= EPS {
            continue;
        }
        let x_left = xa.min(xb);
        let x_right = xa.max(xb);
        let px_start = (x_left.floor() as isize).max(x0 as isize);
        let px_end = (x_right.ceil() as isize + 1).min((x0 + win_w) as isize);

        for px in px_start..px_end {
            let fx0 = px as f64;
            let fx1 = fx0 + 1.0;
            let contrib = integrate_x_cell(xa, ya, xb, yb, fx0, fx1);
            let idx = (py as usize - y0) * win_w + (px as usize - x0);
            cov[idx] += contrib;
        }
        // Pixels strictly to the right of x_right (fx0 >= x_right) have x clamped to fx0,
        // contributing (fx1 - fx0) * dy = dy.
        for px in px_end..((x0 + win_w) as isize) {
            let idx = (py as usize - y0) * win_w + (px as usize - x0);
            cov[idx] += dy;
        }
    }
}

fn clip_y(a: Point2D<f64>, b: Point2D<f64>, y_lo: f64, y_hi: f64) -> Option<(f64, f64, f64, f64)> {
    let min_y = a.y.min(b.y);
    let max_y = a.y.max(b.y);
    if max_y <= y_lo || min_y >= y_hi {
        return None;
    }
    let dy = b.y - a.y;
    if dy.abs() <= EPS {
        return None;
    }
    let t0 = ((y_lo - a.y) / dy).clamp(0.0, 1.0);
    let t1 = ((y_hi - a.y) / dy).clamp(0.0, 1.0);
    let (ta, tb) = if dy > 0.0 { (t0, t1) } else { (t1, t0) };
    if (tb - ta).abs() <= EPS {
        return None;
    }
    let ya = a.y + ta * dy;
    let yb = a.y + tb * dy;
    let xa = a.x + ta * (b.x - a.x);
    let xb = a.x + tb * (b.x - a.x);
    Some((ya, yb, xa, xb))
}

fn integrate_x_cell(xa: f64, ya: f64, xb: f64, yb: f64, fx0: f64, fx1: f64) -> f64 {
    let dx = xb - xa;
    let dy = yb - ya;
    if dx.abs() <= EPS {
        if xa <= fx0 {
            return dy;
        }
        if xa >= fx1 {
            return 0.0;
        }
        return (fx1 - xa) * dy;
    }
    // Split segment at x = fx0 and x = fx1.
    let mut ts = [0.0, 1.0, 0.0, 0.0];
    let mut len = 2usize;
    let t_left = (fx0 - xa) / dx;
    if t_left > EPS && t_left < 1.0 - EPS {
        ts[len] = t_left;
        len += 1;
    }
    let t_right = (fx1 - xa) / dx;
    if t_right > EPS && t_right < 1.0 - EPS {
        ts[len] = t_right;
        len += 1;
    }
    ts[..len].sort_by(|u, v| u.total_cmp(v));

    let mut sum = 0.0;
    for k in 0..(len - 1) {
        let (t0, t1) = (ts[k], ts[k + 1]);
        if t1 - t0 <= EPS {
            continue;
        }
        let x0 = xa + t0 * dx;
        let x1 = xa + t1 * dx;
        let x_mid = 0.5 * (x0 + x1);
        let sub_dy = (t1 - t0) * dy;
        if x_mid <= fx0 {
            sum += sub_dy;
        } else if x_mid < fx1 {
            sum += (fx1 - x_mid) * sub_dy;
        }
    }
    sum
}

fn is_finite(p: Point2D<f64>) -> bool {
    p.x.is_finite() && p.y.is_finite()
}
