//! Geometric prior energy and self-intersection guards for the 10-DOF bezigon optimizer.

use kurva_types::{BezierSegment, Point2D};

const LAMBDA_CURV: f64 = 0.002;
const LAMBDA_HANDLE: f64 = 0.005;
const TAU_MIN_RATIO: f64 = 0.04;
const EPS: f64 = 1.0e-9;

/// Combined geometric prior energy `lambda_curv * E_fair + lambda_handle * E_handle_balance`.
/// Returns `None` if the segment pair violates self-intersection or handle-collapse/twist guards.
pub(crate) fn prior_energy_pair(a: &BezierSegment, b: &BezierSegment) -> Option<f64> {
    prior_energy_pair_weighted(a, b, 1.0)
}

/// Contrast-weighted geometric prior energy scaling curvature fairness by `curv_mult`.
pub(crate) fn prior_energy_pair_weighted(
    a: &BezierSegment,
    b: &BezierSegment,
    curv_mult: f64,
) -> Option<f64> {
    if !seg_valid(a) || !seg_valid(b) || !curv_mult.is_finite() {
        return None;
    }
    if pair_self_intersects(a, b) {
        return None;
    }
    let e_fair = seg_fairness(a) + seg_fairness(b);
    let e_handle = seg_handle_balance(a) + seg_handle_balance(b);
    let total = LAMBDA_CURV * curv_mult.max(1.0) * e_fair + LAMBDA_HANDLE * e_handle;
    total.is_finite().then_some(total)
}

pub(crate) fn seg_valid(seg: &BezierSegment) -> bool {
    let pts = [seg.p0, seg.p1, seg.p2, seg.p3];
    if !pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return false;
    }
    let chord_sq = seg.p0.distance_squared(seg.p3);
    if chord_sq <= 1.0e-8 {
        return true;
    }
    let chord = chord_sq.sqrt();
    let h1 = seg.p0.distance(seg.p1);
    let h2 = seg.p3.distance(seg.p2);
    // Reject collapsed handles on curved segments or severe twists.
    if chord > 1.5 && (h1 < TAU_MIN_RATIO * chord && h2 < TAU_MIN_RATIO * chord) {
        return false;
    }
    let dx = seg.p3.x - seg.p0.x;
    let dy = seg.p3.y - seg.p0.y;
    let dot1 = (seg.p1.x - seg.p0.x) * dx + (seg.p1.y - seg.p0.y) * dy;
    let dot2 = (seg.p3.x - seg.p2.x) * dx + (seg.p3.y - seg.p2.y) * dy;
    dot1 >= -0.15 * chord_sq && dot2 >= -0.15 * chord_sq
}

fn seg_fairness(seg: &BezierSegment) -> f64 {
    let d1x = seg.p0.x - 2.0 * seg.p1.x + seg.p2.x;
    let d1y = seg.p0.y - 2.0 * seg.p1.y + seg.p2.y;
    let d2x = seg.p1.x - 2.0 * seg.p2.x + seg.p3.x;
    let d2y = seg.p1.y - 2.0 * seg.p2.y + seg.p3.y;
    d1x * d1x + d1y * d1y + d2x * d2x + d2y * d2y
}

fn seg_handle_balance(seg: &BezierSegment) -> f64 {
    let chord = seg.p0.distance(seg.p3).max(EPS);
    let h1 = seg.p0.distance(seg.p1);
    let h2 = seg.p3.distance(seg.p2);
    let ratio_diff = (h1 - h2) / chord;
    ratio_diff * ratio_diff
}

fn pair_self_intersects(a: &BezierSegment, b: &BezierSegment) -> bool {
    const STEPS: usize = 6;
    let mut pts = [Point2D::new(0.0, 0.0); STEPS * 2 + 1];
    for (i, slot) in pts.iter_mut().enumerate().take(STEPS) {
        *slot = a.sample(i as f64 / STEPS as f64);
    }
    for i in 0..=STEPS {
        pts[STEPS + i] = b.sample(i as f64 / STEPS as f64);
    }
    let m = pts.len() - 1;
    for i in 0..m {
        for j in (i + 2)..m {
            if segments_properly_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]) {
                return true;
            }
        }
    }
    false
}

fn segments_properly_intersect(
    a0: Point2D<f64>,
    a1: Point2D<f64>,
    b0: Point2D<f64>,
    b1: Point2D<f64>,
) -> bool {
    let d1 = orient(b0, b1, a0);
    let d2 = orient(b0, b1, a1);
    let d3 = orient(a0, a1, b0);
    let d4 = orient(a0, a1, b1);
    ((d1 > EPS && d2 < -EPS) || (d1 < -EPS && d2 > EPS))
        && ((d3 > EPS && d4 < -EPS) || (d3 < -EPS && d4 > EPS))
}

fn orient(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Fast `O(perimeter)` subpixel knot alignment against `source_rgb` / `source_rgba`.
pub(crate) fn align_knots_subpixel(
    graph: &mut kurva_types::VectorGraph,
    source_rgb: Option<&[u8]>,
    width: usize,
    height: usize,
) {
    let Some(bytes) = source_rgb else {
        return;
    };
    let n_px = width.saturating_mul(height);
    let stride = if bytes.len() == n_px.saturating_mul(4) {
        4
    } else if bytes.len() == n_px.saturating_mul(3) {
        3
    } else {
        return;
    };
    if width < 3 || height < 3 {
        return;
    }

    for ci in 0..graph.chains.len() {
        if !graph.chains[ci].primitives.is_empty()
            || graph.chains[ci]
                .segments
                .iter()
                .all(|&s| crate::graph_fit::is_collinear_bezier(s))
        {
            continue;
        }
        let (Some(lid), Some(rid)) = (graph.chains[ci].left_region, graph.chains[ci].right_region)
        else {
            continue;
        };
        let (Some(lr), Some(rr)) = (graph.regions.get(lid), graph.regions.get(rid)) else {
            continue;
        };
        let mid_r = 0.5 * (f64::from(lr.color.r) + f64::from(rr.color.r));
        let mid_g = 0.5 * (f64::from(lr.color.g) + f64::from(rr.color.g));
        let mid_b = 0.5 * (f64::from(lr.color.b) + f64::from(rr.color.b));

        let seg_len = graph.chains[ci].segments.len();
        for k in 0..seg_len.saturating_sub(1) {
            let s0 = graph.chains[ci].segments[k];
            let s1 = graph.chains[ci].segments[k + 1];
            let tx = s1.p3.x - s0.p0.x;
            let ty = s1.p3.y - s0.p0.y;
            let t_len = tx.hypot(ty);
            if t_len <= 1.0e-6 {
                continue;
            }
            let (nx, ny) = (-ty / t_len, tx / t_len);
            let mut best_s = 0.0_f64;
            let mut best_err = f64::INFINITY;
            for step in -4..=4 {
                let s = f64::from(step) * 0.08;
                let sx = s0.p3.x + s * nx;
                let sy = s0.p3.y + s * ny;
                let [r, g, b] = bilinear_rgb(bytes, stride, width, height, sx, sy);
                let dr = r - mid_r;
                let dg = g - mid_g;
                let db = b - mid_b;
                let err = dr * dr + dg * dg + db * db;
                if err < best_err {
                    best_err = err;
                    best_s = s;
                }
            }
            if best_s.abs() > 0.05 {
                let mut ta = s0;
                let mut tb = s1;
                let dx = best_s * nx;
                let dy = best_s * ny;
                ta.p2.x += dx * 0.5;
                ta.p2.y += dy * 0.5;
                ta.p3.x += dx;
                ta.p3.y += dy;
                tb.p0.x += dx;
                tb.p0.y += dy;
                tb.p1.x += dx * 0.5;
                tb.p1.y += dy * 0.5;
                if prior_energy_pair(&ta, &tb).is_some() {
                    graph.chains[ci].segments[k] = ta;
                    graph.chains[ci].segments[k + 1] = tb;
                }
            }
        }
    }
}

fn bilinear_rgb(bytes: &[u8], stride: usize, w: usize, h: usize, x: f64, y: f64) -> [f64; 3] {
    let cx = (x - 0.5).clamp(0.0, (w - 1) as f64);
    let cy = (y - 0.5).clamp(0.0, (h - 1) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;
    let mut out = [0.0; 3];
    let weights = [
        ((1.0 - fx) * (1.0 - fy), (y0 * w + x0) * stride),
        (fx * (1.0 - fy), (y0 * w + x1) * stride),
        ((1.0 - fx) * fy, (y1 * w + x0) * stride),
        (fx * fy, (y1 * w + x1) * stride),
    ];
    for (wt, off) in weights {
        for c in 0..3 {
            out[c] += wt * f64::from(bytes[off + c]);
        }
    }
    out
}
