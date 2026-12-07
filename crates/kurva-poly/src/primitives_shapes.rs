//! Analytic shape fitters (ellipse, polygon, star, Kasa circle) for `primitives_fit`.

use kurva_types::{Point2D, RecognizedShape};

use crate::primitives_fit::PrimitiveKind;

pub(crate) fn fit_ellipse_ring(
    pts: &[Point2D<f64>],
    tol: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let distinct = strip_closing(pts);
    if distinct.len() < 8 {
        return None;
    }
    let n = distinct.len() as f64;
    let (mx, my) = distinct
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.x, a.1 + p.y));
    let (mx, my) = (mx / n, my / n);
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for p in distinct {
        let (dx, dy) = (p.x - mx, p.y - my);
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    cxx /= n;
    cxy /= n;
    cyy /= n;
    let trace = cxx + cyy;
    let det = cxx * cyy - cxy * cxy;
    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
    let l1 = 0.5 * (trace + disc);
    let l2 = 0.5 * (trace - disc);
    if l2 <= 1.0e-6 || det <= 0.0 {
        return None;
    }
    let rx = (2.0 * l1).sqrt();
    let ry = (2.0 * l2).sqrt();
    if rx / ry < 1.02 || ry < 2.0 {
        return None;
    }
    let rot = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let (cr, sr) = (rot.cos(), rot.sin());
    let mut max_err = 0.0_f64;
    for p in distinct {
        let (dx, dy) = (p.x - mx, p.y - my);
        let u = dx * cr + dy * sr;
        let v = -dx * sr + dy * cr;
        let q = ((u / rx).powi(2) + (v / ry).powi(2)).sqrt();
        let err = if q > 1.0e-9 {
            (u - u / q).hypot(v - v / q)
        } else {
            ry
        };
        if err > max_err {
            max_err = err;
        }
    }
    if max_err > tol {
        return None;
    }
    Some((mx, my, rx, ry, rot, max_err))
}

pub(crate) fn detect_polygon_or_star(
    pts: &[Point2D<f64>],
    tol: f64,
) -> Option<(RecognizedShape, PrimitiveKind)> {
    let distinct = strip_closing(pts);
    let n = distinct.len();
    if !(3..=24).contains(&n) {
        return None;
    }
    let (cx, cy) = distinct
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.x, a.1 + p.y));
    let center = Point2D::new(cx / n as f64, cy / n as f64);
    let radii: Vec<f64> = distinct.iter().map(|p| p.distance(center)).collect();
    let r_mean = radii.iter().sum::<f64>() / n as f64;
    if r_mean < 2.5 {
        return None;
    }
    let r_dev = radii.iter().map(|r| (r - r_mean).abs()).fold(0.0, f64::max);
    if r_dev <= tol {
        return Some((
            RecognizedShape::Polygon,
            PrimitiveKind::Polygon {
                center,
                radius: r_mean,
                sides: n,
            },
        ));
    }
    if n >= 6 && n.is_multiple_of(2) {
        let even_r: f64 = radii.iter().step_by(2).sum::<f64>() / (n / 2) as f64;
        let odd_r: f64 = radii.iter().skip(1).step_by(2).sum::<f64>() / (n / 2) as f64;
        let (outer, inner) = if even_r >= odd_r {
            (even_r, odd_r)
        } else {
            (odd_r, even_r)
        };
        if outer > inner * 1.2 {
            let ok = radii.iter().enumerate().all(|(i, &r)| {
                let target = if (i % 2 == 0) == (even_r >= odd_r) {
                    outer
                } else {
                    inner
                };
                (r - target).abs() <= tol
            });
            if ok {
                return Some((
                    RecognizedShape::Star,
                    PrimitiveKind::Star {
                        center,
                        outer_r: outer,
                        inner_r: inner,
                        points: n / 2,
                    },
                ));
            }
        }
    }
    None
}

pub(crate) fn kasa_circle(pts: &[Point2D<f64>]) -> Option<(f64, f64, f64, f64)> {
    let n = pts.len() as f64;
    let (mx, my) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.x, a.1 + p.y));
    let (mx, my) = (mx / n, my / n);
    let (mut suu, mut suv, mut svv, mut suuu, mut suvv, mut suuv, mut svvv) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let (u, v) = (p.x - mx, p.y - my);
        let (u2, v2) = (u * u, v * v);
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
    let uc = (0.5 * (suuu + suvv) * svv - 0.5 * (suuv + svvv) * suv) / det;
    let vc = (suu * 0.5 * (suuv + svvv) - suv * 0.5 * (suuu + suvv)) / det;
    let (cx, cy) = (mx + uc, my + vc);
    if !cx.is_finite() || !cy.is_finite() {
        return None;
    }
    let r = pts.iter().map(|p| (p.x - cx).hypot(p.y - cy)).sum::<f64>() / n;
    if !r.is_finite() || r < 1.0 {
        return None;
    }
    let max_dev = pts
        .iter()
        .map(|p| ((p.x - cx).hypot(p.y - cy) - r).abs())
        .fold(0.0_f64, f64::max);
    Some((cx, cy, r, max_dev))
}

pub(crate) fn strip_closing(ring: &[Point2D<f64>]) -> &[Point2D<f64>] {
    if ring.len() >= 2 && ring[0].distance(ring[ring.len() - 1]) <= 1.0e-9 {
        &ring[..ring.len() - 1]
    } else {
        ring
    }
}
