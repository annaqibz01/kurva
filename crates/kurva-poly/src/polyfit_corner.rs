//! Three-way local geometric corner classifier for PolyFit DP chains.
//!
//! Evaluates each intermediate simplified vertex against three local hypotheses
//! (`SingleCurve`, `LineLine`, `CurveLine`) to separate true G0 cusps from smooth
//! low-curvature bends.

use kurva_types::Point2D;

const EPS: f64 = 1.0e-9;

/// Local geometric hypothesis selected for a simplified chain vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CornerClass {
    SingleCurve,
    LineLine,
    CurveLine,
}

/// Classify an intermediate vertex `pts[mid]` given neighbors `pts[prev]` and `pts[next]`,
/// plus the raw contour samples `raw[i_prev..=i_next]`.
pub(crate) fn classify_vertex(
    raw: &[Point2D<f64>],
    i_prev: usize,
    i_mid: usize,
    i_next: usize,
    corner_threshold_deg: f64,
) -> CornerClass {
    if i_mid <= i_prev || i_next <= i_mid || i_next >= raw.len() {
        return CornerClass::SingleCurve;
    }
    let a = raw[i_prev];
    let b = raw[i_mid];
    let c = raw[i_next];

    let turn_deg = turning_angle_deg(a, b, c);
    if !turn_deg.is_finite() {
        return CornerClass::SingleCurve;
    }
    if turn_deg >= corner_threshold_deg.max(35.0) {
        let e_single = single_curve_sse(raw, i_prev, i_mid, i_next);
        let e_ll = line_sse(&raw[i_prev..=i_mid]) + line_sse(&raw[i_mid..=i_next]);
        let e_cl = (curve_sse(&raw[i_prev..=i_mid]) + line_sse(&raw[i_mid..=i_next]))
            .min(line_sse(&raw[i_prev..=i_mid]) + curve_sse(&raw[i_mid..=i_next]));

        // Complexity penalties (BIC-style) for each hypothesis.
        let c_single = e_single + 0.05;
        let c_ll = e_ll + 0.08;
        let c_cl = e_cl + 0.10;

        if c_ll <= c_single && c_ll <= c_cl {
            return CornerClass::LineLine;
        }
        if c_cl <= c_single {
            return CornerClass::CurveLine;
        }
        if turn_deg >= corner_threshold_deg {
            return CornerClass::LineLine;
        }
    }

    // Also detect clear sharp corners even below default threshold if LineLine
    // dramatically outperforms SingleCurve.
    let e_single = single_curve_sse(raw, i_prev, i_mid, i_next);
    let e_ll = line_sse(&raw[i_prev..=i_mid]) + line_sse(&raw[i_mid..=i_next]);
    let e_cl = (curve_sse(&raw[i_prev..=i_mid]) + line_sse(&raw[i_mid..=i_next]))
        .min(line_sse(&raw[i_prev..=i_mid]) + curve_sse(&raw[i_mid..=i_next]));

    if turn_deg > 22.0 && e_ll + 0.06 < e_single * 0.55 {
        return CornerClass::LineLine;
    }
    if turn_deg > 22.0 && e_cl + 0.08 < e_single * 0.55 {
        return CornerClass::CurveLine;
    }
    CornerClass::SingleCurve
}

/// Check if an endpoint of an open chain exhibits a sharp incoming/outgoing corner
/// relative to its adjacent interior samples.
pub(crate) fn is_endpoint_corner(pts: &[Point2D<f64>], at_start: bool, thresh_deg: f64) -> bool {
    if pts.len() < 3 {
        return false;
    }
    let (a, b, c) = if at_start {
        (pts[0], pts[1], pts[2])
    } else {
        let n = pts.len();
        (pts[n - 3], pts[n - 2], pts[n - 1])
    };
    turning_angle_deg(a, b, c) >= thresh_deg
}

pub(crate) fn turning_angle_deg(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    let (ux, uy) = (b.x - a.x, b.y - a.y);
    let (vx, vy) = (c.x - b.x, c.y - b.y);
    let lu = (ux * ux + uy * uy).sqrt();
    let lv = (vx * vx + vy * vy).sqrt();
    if lu <= EPS || lv <= EPS {
        return 0.0;
    }
    let dot = ((ux * vx + uy * vy) / (lu * lv)).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

fn line_sse(pts: &[Point2D<f64>]) -> f64 {
    if pts.len() <= 2 {
        return 0.0;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let mut sum = 0.0;
    for &p in &pts[1..pts.len() - 1] {
        sum += point_seg_dist_sq(p, a, b);
    }
    sum
}

/// Fit a smooth quadratic Bezier through `a -> ctrl -> c` where `ctrl` passes
/// smoothly near `b` without a G0 cusp, and measure SSE over `raw[i_prev..=i_next]`.
fn single_curve_sse(raw: &[Point2D<f64>], i_prev: usize, i_mid: usize, i_next: usize) -> f64 {
    let a = raw[i_prev];
    let b = raw[i_mid];
    let c = raw[i_next];
    // Quadratic Bezier passing through b at t=0.5 has control point 2*b - 0.5*(a+c).
    let ctrl = Point2D::new(2.0 * b.x - 0.5 * (a.x + c.x), 2.0 * b.y - 0.5 * (a.y + c.y));
    let total = (i_next - i_prev) as f64;
    let mut sse = 0.0;
    for (offset, &p) in raw[i_prev..=i_next].iter().enumerate() {
        let t = offset as f64 / total.max(1.0);
        let mt = 1.0 - t;
        let qx = mt * mt * a.x + 2.0 * mt * t * ctrl.x + t * t * c.x;
        let qy = mt * mt * a.y + 2.0 * mt * t * ctrl.y + t * t * c.y;
        let dx = p.x - qx;
        let dy = p.y - qy;
        sse += dx * dx + dy * dy;
    }
    sse
}

fn curve_sse(pts: &[Point2D<f64>]) -> f64 {
    if pts.len() <= 2 {
        return 0.0;
    }
    let mid = pts.len() / 2;
    single_curve_sse(pts, 0, mid, pts.len() - 1)
}

pub(crate) fn point_seg_dist_sq(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1.0e-18 {
        return p.distance_squared(a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let proj = Point2D::new(a.x + t * dx, a.y + t * dy);
    p.distance_squared(proj)
}
