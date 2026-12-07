//! Scale-Invariant Minimum Variation Curve (SI-MVC), Hobby/clothoid initialization,
//! and cubic handle arm ratio clamping (`<= 0.85`).

use kurva_types::{BezierSegment, GraphChain, Point2D};

use crate::simvc_guard::pair_self_intersects;

pub(crate) const MAX_HANDLE_RATIO: f64 = 0.85;
const EPS: f64 = 1.0e-9;

/// Clamp cubic Bezier handle arm lengths to `<= 0.85 * chord` and prevent reverse twists.
pub(crate) fn clamp_handle_ratio(seg: &mut BezierSegment) {
    let (dx, dy) = (seg.p3.x - seg.p0.x, seg.p3.y - seg.p0.y);
    let chord = dx.hypot(dy);
    if chord <= 1.0e-6 {
        return;
    }
    let max_len = MAX_HANDLE_RATIO * chord;
    let (ux, uy) = (dx / chord, dy / chord);

    let (mut h1x, mut h1y) = (seg.p1.x - seg.p0.x, seg.p1.y - seg.p0.y);
    let dot1 = h1x * ux + h1y * uy;
    if dot1 < -0.10 * chord {
        let proj = -0.10 * chord - dot1;
        h1x += proj * ux;
        h1y += proj * uy;
    }
    let l1 = h1x.hypot(h1y);
    if l1 > max_len {
        h1x *= max_len / l1;
        h1y *= max_len / l1;
    }
    seg.p1 = Point2D::new(seg.p0.x + h1x, seg.p0.y + h1y);

    let (mut h2x, mut h2y) = (seg.p2.x - seg.p3.x, seg.p2.y - seg.p3.y);
    let dot2 = -(h2x * ux + h2y * uy);
    if dot2 < -0.10 * chord {
        let proj = -0.10 * chord - dot2;
        h2x -= proj * ux;
        h2y -= proj * uy;
    }
    let l2 = h2x.hypot(h2y);
    if l2 > max_len {
        h2x *= max_len / l2;
        h2y *= max_len / l2;
    }
    seg.p2 = Point2D::new(seg.p3.x + h2x, seg.p3.y + h2y);
}

/// Initialize smooth internal cubic handles via Hobby's spline / clothoid velocity estimates.
pub(crate) fn init_hobby_handles(chain: &mut GraphChain) {
    let m = chain.segments.len();
    if m < 2 || !chain.primitives.is_empty() {
        return;
    }
    for k in 0..(m - 1) {
        let (mut s0, mut s1) = (chain.segments[k], chain.segments[k + 1]);
        let (d0, d1) = (
            Point2D::new(s0.p3.x - s0.p0.x, s0.p3.y - s0.p0.y),
            Point2D::new(s1.p3.x - s1.p0.x, s1.p3.y - s1.p0.y),
        );
        let (l0, l1) = (d0.x.hypot(d0.y), d1.x.hypot(d1.y));
        if l0 <= 1.0e-3 || l1 <= 1.0e-3 {
            continue;
        }
        let (u0, u1) = (
            Point2D::new(d0.x / l0, d0.y / l0),
            Point2D::new(d1.x / l1, d1.y / l1),
        );
        if u0.x * u1.x + u0.y * u1.y <= 0.35 {
            continue;
        }
        let (tx, ty) = (l1 * u0.x + l0 * u1.x, l1 * u0.y + l0 * u1.y);
        let tn = tx.hypot(ty);
        if tn <= EPS {
            continue;
        }
        let t_hat = Point2D::new(tx / tn, ty / tn);
        let alpha = (u0.x * t_hat.y - u0.y * t_hat.x).atan2(u0.x * t_hat.x + u0.y * t_hat.y);
        let beta = (t_hat.x * u1.y - t_hat.y * u1.x).atan2(t_hat.x * u1.x + t_hat.y * u1.y);
        let h_in =
            ((l0 / 3.0) * hobby_velocity(beta, alpha)).clamp(0.08 * l0, MAX_HANDLE_RATIO * l0);
        let h_out =
            ((l1 / 3.0) * hobby_velocity(alpha, beta)).clamp(0.08 * l1, MAX_HANDLE_RATIO * l1);

        let (orig_mid0, orig_mid1) = (s0.sample(0.5), s1.sample(0.5));
        s0.p2 = Point2D::new(s0.p3.x - h_in * t_hat.x, s0.p3.y - h_in * t_hat.y);
        s1.p1 = Point2D::new(s1.p0.x + h_out * t_hat.x, s1.p0.y + h_out * t_hat.y);
        clamp_handle_ratio(&mut s0);
        clamp_handle_ratio(&mut s1);
        if s0.sample(0.5).distance(orig_mid0) <= 0.50
            && s1.sample(0.5).distance(orig_mid1) <= 0.50
            && !pair_self_intersects(&s0, &s1)
        {
            chain.segments[k] = s0;
            chain.segments[k + 1] = s1;
        }
    }
}

#[inline]
fn hobby_velocity(theta: f64, phi: f64) -> f64 {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    let num = 2.0 + std::f64::consts::SQRT_2 * (st - sp / 16.0) * (sp - st / 16.0) * (ct - cp);
    let den = 3.0 * (1.0 + 0.618_033_988_75 * ct + 0.381_966_011_25 * cp);
    if den.abs() > 1.0e-6 {
        (num / den).clamp(0.25, 1.5)
    } else {
        1.0
    }
}

/// Signed curvature `kappa(t)` and sample point `B(t)` on a cubic Bezier segment.
pub(crate) fn seg_curvature(seg: &BezierSegment, t: f64) -> (Point2D<f64>, f64) {
    let u = 1.0 - t;
    let dx = 3.0
        * (u * u * (seg.p1.x - seg.p0.x)
            + 2.0 * u * t * (seg.p2.x - seg.p1.x)
            + t * t * (seg.p3.x - seg.p2.x));
    let dy = 3.0
        * (u * u * (seg.p1.y - seg.p0.y)
            + 2.0 * u * t * (seg.p2.y - seg.p1.y)
            + t * t * (seg.p3.y - seg.p2.y));
    let ddx = 6.0
        * (u * (seg.p2.x - 2.0 * seg.p1.x + seg.p0.x) + t * (seg.p3.x - 2.0 * seg.p2.x + seg.p1.x));
    let ddy = 6.0
        * (u * (seg.p2.y - 2.0 * seg.p1.y + seg.p0.y) + t * (seg.p3.y - 2.0 * seg.p2.y + seg.p1.y));
    let v2 = dx * dx + dy * dy;
    let v = v2.sqrt();
    let k = if v > 1.0e-3 {
        (dx * ddy - dy * ddx) / (v2 * v)
    } else {
        0.0
    };
    (seg.sample(t), if k.is_finite() { k } else { 0.0 })
}

/// Exact Scale-Invariant Minimum Variation Curve energy `L^3 * int (dk/ds)^2 ds` for a segment.
#[allow(dead_code)]
pub(crate) fn segment_si_mvc_energy(seg: &BezierSegment) -> f64 {
    let mut pts = [(Point2D::new(0.0, 0.0), 0.0); 12];
    for (i, slot) in pts.iter_mut().enumerate() {
        *slot = seg_curvature(seg, (i as f64 + 0.5) / 12.0);
    }
    let (mut len, mut mvc) = (0.0, 0.0);
    for w in pts.windows(2) {
        let ds = w[0].0.distance(w[1].0);
        if ds > 1.0e-3 {
            let dk = (w[1].1 - w[0].1) / ds;
            mvc += dk * dk * ds;
            len += ds;
        }
    }
    len * len * len * mvc
}

/// Fill 15-element residual vector: 7 SI-MVC residuals for `a`, 7 for `b`, and 1 G2 knot jump.
pub(crate) fn pair_simvc_g2_residuals(
    a: &BezierSegment,
    b: &BezierSegment,
    w_mvc: f64,
    w_g2: f64,
    out: &mut [f64; 15],
) {
    fill_seg_mvc_residuals(a, w_mvc, &mut out[0..7]);
    fill_seg_mvc_residuals(b, w_mvc, &mut out[7..14]);
    let (_, ka) = seg_curvature(a, 0.95);
    let (_, kb) = seg_curvature(b, 0.05);
    let (ta, tb) = (
        Point2D::new(a.p3.x - a.p2.x, a.p3.y - a.p2.y),
        Point2D::new(b.p1.x - b.p0.x, b.p1.y - b.p0.y),
    );
    let (la, lb) = (ta.x.hypot(ta.y), tb.x.hypot(tb.y));
    let is_smooth = la > 1.0e-4 && lb > 1.0e-4 && (ta.x * tb.x + ta.y * tb.y) / (la * lb) > 0.85;
    out[14] = if is_smooth { w_g2 * (kb - ka) } else { 0.0 };
}

fn fill_seg_mvc_residuals(seg: &BezierSegment, w_mvc: f64, out: &mut [f64]) {
    let mut pts = [(Point2D::new(0.0, 0.0), 0.0); 8];
    for (i, slot) in pts.iter_mut().enumerate() {
        *slot = seg_curvature(seg, (i as f64 + 0.5) / 8.0);
    }
    let len: f64 = pts.windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
    let scale = w_mvc * len * len.sqrt();
    for (i, w) in pts.windows(2).enumerate() {
        let ds = w[0].0.distance(w[1].0);
        out[i] = if ds > 1.0e-3 {
            scale * (w[1].1 - w[0].1) / ds.sqrt()
        } else {
            0.0
        };
    }
}
