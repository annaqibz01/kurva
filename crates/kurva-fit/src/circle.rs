//! Deterministic algebraic circle and circular-arc primitive fitting.
//!
//! Fits centered least-squares circles (`Kasa` formulation) onto cusp-free closed rings
//! and smooth single-arc corner chains, emitting minimal 90-degree-bounded cubic Bezier
//! spans `(4/3) * tan(theta / 4)` with exact endpoint continuity.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::vec2::{add, dot, mul, norm, sub};
use kurva_types::{BezierSegment, Point2D};

const KAPPA_QUADRANT_ERR_COEFF: f64 = 0.000_272_53;
const MIN_RADIUS: f64 = 2.0;

#[derive(Clone, Copy)]
struct CircleFit {
    center: Point2D<f64>,
    radius: f64,
    rms_dev: f64,
    max_dev: f64,
}

fn fit_kasa(pts: &[Point2D<f64>]) -> Option<CircleFit> {
    if pts.len() < 4 {
        return None;
    }
    let inv_n = 1.0 / pts.len() as f64;
    let mut mx = 0.0;
    let mut my = 0.0;
    for p in pts {
        mx += p.x;
        my += p.y;
    }
    mx *= inv_n;
    my *= inv_n;

    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    let (mut suuu, mut suvv, mut suuv, mut svvv) = (0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let u = p.x - mx;
        let v = p.y - my;
        let u2 = u * u;
        let v2 = v * v;
        suu += u2;
        suv += u * v;
        svv += v2;
        suuu += u2 * u;
        suvv += u * v2;
        suuv += u2 * v;
        svvv += v2 * v;
    }

    let det = suu * svv - suv * suv;
    if det.abs() <= 1.0e-12 * (suu + svv + 1.0).powi(2) {
        return None;
    }
    let rhs_u = 0.5 * (suuu + suvv);
    let rhs_v = 0.5 * (suuv + svvv);
    let uc = (rhs_u * svv - rhs_v * suv) / det;
    let vc = (suu * rhs_v - suv * rhs_u) / det;
    let center = Point2D::new(mx + uc, my + vc);
    if !center.x.is_finite() || !center.y.is_finite() {
        return None;
    }

    let mut sum_r = 0.0;
    for p in pts {
        sum_r += norm(sub(*p, center));
    }
    let radius = sum_r * inv_n;
    if !radius.is_finite() || radius < MIN_RADIUS {
        return None;
    }

    let mut max_dev = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for p in pts {
        let dev = (norm(sub(*p, center)) - radius).abs();
        sum_sq += dev * dev;
        if dev > max_dev {
            max_dev = dev;
        }
    }
    Some(CircleFit {
        center,
        radius,
        rms_dev: (sum_sq * inv_n).sqrt(),
        max_dev,
    })
}

fn wrap_pi(mut angle: f64) -> f64 {
    while angle <= -PI {
        angle += TAU;
    }
    while angle > PI {
        angle -= TAU;
    }
    angle
}

fn unwrapped_sweep(pts: &[Point2D<f64>], center: Point2D<f64>, closed: bool) -> Option<f64> {
    let mut prev = (pts[0].y - center.y).atan2(pts[0].x - center.x);
    let mut total = 0.0_f64;
    let mut sign = 0.0_f64;
    let mut max_step = 0.0_f64;

    let count = if closed { pts.len() + 1 } else { pts.len() };
    for i in 1..count {
        let p = pts[i % pts.len()];
        let curr = (p.y - center.y).atan2(p.x - center.x);
        let d = wrap_pi(curr - prev);
        max_step = max_step.max(d.abs());
        if d.abs() > 0.025 {
            if sign.abs() <= f64::EPSILON {
                sign = d.signum();
            } else if d * sign < 0.0 {
                return None;
            }
        }
        total += d;
        prev = curr;
    }
    if max_step > PI * 0.45 {
        return None;
    }
    Some(total)
}

struct ArcEndpointSpec {
    center: Point2D<f64>,
    radius: f64,
    theta0: f64,
    delta: f64,
    count: usize,
    start_pt: Point2D<f64>,
    end_pt: Point2D<f64>,
}

struct ArcSpan {
    center: Point2D<f64>,
    p0: Point2D<f64>,
    p3: Point2D<f64>,
    theta0: f64,
    theta1: f64,
}

fn cubic_arc_segment(span: ArcSpan, delta: f64, base_radius: f64) -> BezierSegment {
    let handle_scale = (4.0 / 3.0) * (delta.abs() * 0.25).tan();
    let dir = delta.signum();
    let r0 = norm(sub(span.p0, span.center)).max(base_radius * 0.5);
    let r1 = norm(sub(span.p3, span.center)).max(base_radius * 0.5);
    let t0 = Point2D::new(-dir * span.theta0.sin(), dir * span.theta0.cos());
    let t1 = Point2D::new(-dir * span.theta1.sin(), dir * span.theta1.cos());
    BezierSegment {
        p0: span.p0,
        p1: add(span.p0, mul(t0, handle_scale * r0)),
        p2: sub(span.p3, mul(t1, handle_scale * r1)),
        p3: span.p3,
    }
}

fn build_arc_segments(spec: ArcEndpointSpec) -> Vec<BezierSegment> {
    let mut segments = Vec::with_capacity(spec.count);
    for i in 0..spec.count {
        let theta0 = spec.theta0 + i as f64 * spec.delta;
        let theta1 = spec.theta0 + (i + 1) as f64 * spec.delta;
        let p0 = if i == 0 {
            spec.start_pt
        } else {
            Point2D::new(
                spec.center.x + spec.radius * theta0.cos(),
                spec.center.y + spec.radius * theta0.sin(),
            )
        };
        let p3 = if i + 1 == spec.count {
            spec.end_pt
        } else {
            Point2D::new(
                spec.center.x + spec.radius * theta1.cos(),
                spec.center.y + spec.radius * theta1.sin(),
            )
        };
        let span = ArcSpan {
            center: spec.center,
            p0,
            p3,
            theta0,
            theta1,
        };
        segments.push(cubic_arc_segment(span, spec.delta, spec.radius));
    }
    segments
}

fn min_segments_for_sweep(sweep_abs: f64, radius: f64, eps: f64, base_segs: usize) -> usize {
    let target = (eps * 0.40).max(1.0e-6);
    for m in base_segs..=24 {
        let delta = sweep_abs / m as f64;
        if delta > FRAC_PI_2 + 1.0e-6 {
            continue;
        }
        let err = KAPPA_QUADRANT_ERR_COEFF * radius * (delta / FRAC_PI_2).powi(6);
        if err <= target {
            return m;
        }
    }
    ((sweep_abs / FRAC_PI_2).ceil() as usize).max(base_segs)
}

/// Fit an exact closed circle (`4..=24` cubic segments) to a cusp-free periodic ring.
pub(crate) fn fit_closed_circle(ring: &[Point2D<f64>], eps: f64) -> Option<Vec<BezierSegment>> {
    if ring.len() < 9 || eps <= 0.0 {
        return None;
    }
    let distinct = if norm(sub(ring[0], ring[ring.len() - 1])) <= 1.0e-9 {
        &ring[..ring.len() - 1]
    } else {
        ring
    };
    if distinct.len() < 8 {
        return None;
    }

    let fit = fit_kasa(distinct)?;
    let rms_tol = (eps * 0.50).min(0.35);
    let max_tol = (eps * 1.35).min(0.70);
    if fit.rms_dev > rms_tol || fit.max_dev > max_tol {
        return None;
    }
    let sweep = unwrapped_sweep(distinct, fit.center, true)?;
    if (sweep.abs() - TAU).abs() > 0.25 {
        return None;
    }

    let k = min_segments_for_sweep(TAU, fit.radius, eps, 4).max(4);
    let delta = sweep.signum() * TAU / k as f64;
    let theta0 = (distinct[0].y - fit.center.y).atan2(distinct[0].x - fit.center.x);
    Some(build_arc_segments(ArcEndpointSpec {
        center: fit.center,
        radius: fit.radius,
        theta0,
        delta,
        count: k,
        start_pt: distinct[0],
        end_pt: distinct[0],
    }))
}

/// Fit an open circular arc onto a smooth corner-to-corner chain keeping exact endpoints.
pub(crate) fn fit_circular_arc(chain: &[Point2D<f64>], eps: f64) -> Option<Vec<BezierSegment>> {
    if chain.len() < 6 || eps <= 0.0 {
        return None;
    }
    let fit = fit_kasa(chain)?;
    let rms_tol = (eps * 0.45).min(0.28);
    let max_tol = (eps * 1.10).min(0.55);
    if fit.rms_dev > rms_tol || fit.max_dev > max_tol {
        return None;
    }
    let sweep = unwrapped_sweep(chain, fit.center, false)?;
    if sweep.abs() < 0.25 || sweep.abs() > TAU - 0.1 {
        return None;
    }

    let m = min_segments_for_sweep(sweep.abs(), fit.radius, eps, 1);
    let delta = sweep / m as f64;
    let theta0 = (chain[0].y - fit.center.y).atan2(chain[0].x - fit.center.x);
    let segments = build_arc_segments(ArcEndpointSpec {
        center: fit.center,
        radius: fit.radius,
        theta0,
        delta,
        count: m,
        start_pt: chain[0],
        end_pt: chain[chain.len() - 1],
    });

    let max_sample_err = eps * 0.90;
    if !samples_within_arc(chain, &segments, max_sample_err) {
        return None;
    }
    Some(segments)
}

fn samples_within_arc(chain: &[Point2D<f64>], segs: &[BezierSegment], tol: f64) -> bool {
    let mut poly = Vec::with_capacity(segs.len() * 8 + 1);
    for (idx, seg) in segs.iter().enumerate() {
        let start = if idx == 0 { 0 } else { 1 };
        for step in start..=8 {
            poly.push(seg.sample(step as f64 / 8.0));
        }
    }
    let tol_sq = tol * tol;
    chain.iter().all(|&pt| {
        poly.windows(2)
            .map(|edge| point_seg_dist_sq(pt, edge[0], edge[1]))
            .fold(f64::INFINITY, f64::min)
            <= tol_sq
    })
}

fn point_seg_dist_sq(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let ab = sub(b, a);
    let len_sq = dot(ab, ab);
    if len_sq <= 1.0e-18 {
        let d = sub(p, a);
        return dot(d, d);
    }
    let t = (dot(sub(p, a), ab) / len_sq).clamp(0.0, 1.0);
    let d = sub(p, add(a, mul(ab, t)));
    dot(d, d)
}
