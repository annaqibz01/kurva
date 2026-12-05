//! Periodic closed-loop topology: anchor selection, anchor arcs and circular primitives.

use std::f64::consts::{PI, TAU};

use crate::curvature::{Class, CurvatureProfile, KAPPA_MIN};
use crate::geometry::{LoopGeometry, EPS, V2};
use crate::view::LoopView;

/// Loops below this vertex count are never treated as circular primitives.
const MIN_PRIMITIVE_VERTICES: usize = 8;

/// Rotation offset of the seam: the sharpest pinned cusp, else the peak curvature vertex.
///
/// Both candidates are maximizers with a smallest-index tie-break, which makes the seam
/// a deterministic function of the canonical vertex order.
pub(crate) fn anchor_offset(
    geom: &LoopGeometry,
    prof: &CurvatureProfile,
    class: &[Class],
) -> usize {
    let n = geom.pts.len();
    let mut sharpest: Option<(f64, usize)> = None;
    for (index, kind) in class.iter().enumerate() {
        if *kind != Class::Cusp {
            continue;
        }
        if sharpest.is_none_or(|(best, _)| prof.score[index] > best) {
            sharpest = Some((prof.score[index], index));
        }
    }
    if let Some((_, index)) = sharpest {
        return index;
    }
    let mut peak: Option<(f64, usize)> = None;
    for (index, smoothed) in prof.smoothed.iter().enumerate().take(n) {
        let response = smoothed.abs();
        if peak.is_none_or(|(best, _)| response > best) {
            peak = Some((response, index));
        }
    }
    peak.map_or(0, |(_, index)| index)
}

/// Index ranges delimited by pinned cusps; a cusp-free loop yields the single arc `(0, n)`.
pub(crate) fn arcs(view: &LoopView) -> Vec<(usize, usize)> {
    let mut anchors = vec![0usize];
    for (index, is_cusp) in view.cusp.iter().enumerate().take(view.n).skip(1) {
        if *is_cusp {
            anchors.push(index);
        }
    }
    let mut out: Vec<(usize, usize)> = anchors.windows(2).map(|pair| (pair[0], pair[1])).collect();
    let last = anchors[anchors.len() - 1];
    out.push((last, view.n));
    out
}

fn centroid(pts: &[V2]) -> V2 {
    let count = pts.len() as f64;
    let mut sum = V2::new(0.0, 0.0);
    for point in pts {
        sum = sum.add(*point);
    }
    sum.scale(1.0 / count)
}

fn kasa_circle(pts: &[V2]) -> Option<(V2, f64, f64, f64)> {
    if pts.len() < MIN_PRIMITIVE_VERTICES {
        return None;
    }
    let center_mean = centroid(pts);
    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    let (mut suuu, mut suvv, mut suuv, mut svvv) = (0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let u = p.x - center_mean.x;
        let v = p.y - center_mean.y;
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
    let rhs_u = 0.5 * (suuu + suvv);
    let rhs_v = 0.5 * (suuv + svvv);
    let center = V2::new(
        center_mean.x + (rhs_u * svv - rhs_v * suv) / det,
        center_mean.y + (suu * rhs_v - suv * rhs_u) / det,
    );
    let radius = pts.iter().map(|point| point.distance(center)).sum::<f64>() / pts.len() as f64;
    if !radius.is_finite() || radius <= 2.0 {
        return None;
    }
    let mut max_dev = 0.0_f64;
    let mut sum_sq_dev = 0.0_f64;
    let mut prev = pts[0].sub(center).angle();
    let mut sweep = 0.0_f64;
    let mut sign = 0.0_f64;
    for i in 1..=pts.len() {
        let p = pts[i % pts.len()];
        let dev = (p.distance(center) - radius).abs();
        max_dev = max_dev.max(dev);
        sum_sq_dev += dev * dev;
        let curr = p.sub(center).angle();
        let mut d = curr - prev;
        while d <= -PI {
            d += TAU;
        }
        while d > PI {
            d -= TAU;
        }
        if d.abs() > PI * 0.5 {
            return None;
        }
        if d.abs() > 0.025 {
            if sign.abs() <= f64::EPSILON {
                sign = d.signum();
            } else if d * sign < 0.0 {
                return None;
            }
        }
        sweep += d;
        prev = curr;
    }
    if (sweep.abs() - TAU).abs() > 0.25 {
        return None;
    }
    let rms_dev = (sum_sq_dev / pts.len() as f64).sqrt();
    Some((center, radius, rms_dev, max_dev))
}

/// Regular polygon sampling of a loop whose radial deviation stays within circular tolerance.
///
/// The side count follows from the sagitta bound `R * (1 - cos(pi / k)) <= epsilon`.
pub(crate) fn circular_primitive(
    geom: &LoopGeometry,
    offset: usize,
    epsilon: f64,
) -> Option<Vec<V2>> {
    let n = geom.pts.len();
    if n < MIN_PRIMITIVE_VERTICES {
        return None;
    }
    let mean = geom.kappa.iter().map(|k| k.abs()).sum::<f64>() / n as f64;
    if mean < KAPPA_MIN {
        return None;
    }
    let (center, radius, rms_dev, max_dev) = kasa_circle(&geom.pts)?;
    let rms_tol = (epsilon * 0.45).clamp(1.0e-6, 0.30);
    let max_tol = (epsilon * 1.35).clamp(1.0e-6, 0.65);
    if rms_dev > rms_tol || max_dev > max_tol {
        return None;
    }
    let curve_eps = epsilon.min(0.10);
    let sagitta = (curve_eps / radius).clamp(0.0, 1.0 - 1e-6);
    let step = (1.0 - sagitta).clamp(-1.0, 1.0).acos();
    if step <= EPS {
        return None;
    }
    let sides = (PI / step).ceil() as usize;
    if sides >= n {
        return None;
    }
    let sides = sides.max(16.min(n - 1)).max(3);
    let phase = geom.pts[offset].sub(center).angle();
    let mut out = Vec::with_capacity(sides);
    for corner in 0..sides {
        let angle = phase + TAU * corner as f64 / sides as f64;
        out.push(V2::new(
            center.x + radius * angle.cos(),
            center.y + radius * angle.sin(),
        ));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::analyze_closed;

    fn disc(sides: usize, radius: f64) -> LoopGeometry {
        let pts: Vec<V2> = (0..sides)
            .map(|k| {
                let angle = TAU * k as f64 / sides as f64;
                V2::new(radius * angle.cos(), radius * angle.sin())
            })
            .collect();
        match analyze_closed(&pts) {
            Ok(geom) => geom,
            Err(error) => panic!("expected closed loop, got {error}"),
        }
    }

    #[test]
    fn a_circle_samples_a_regular_polygon_inside_the_sagitta_bound() {
        let geom = disc(32, 10.0);
        let polygon = match circular_primitive(&geom, 0, 1.0) {
            Some(polygon) => polygon,
            None => panic!("expected a circular primitive"),
        };
        assert!((3..32).contains(&polygon.len()));
        for point in &polygon {
            let radius = point.norm();
            assert!((radius - 10.0).abs() < 1e-9);
        }
    }

    #[test]
    fn tiny_epsilon_keeps_the_original_resolution() {
        let geom = disc(32, 10.0);
        assert!(circular_primitive(&geom, 0, 1e-4).is_none());
    }

    #[test]
    fn high_res_staircase_circle_collapses_within_radial_bound() {
        let sides = 512_usize;
        let radius = 300.0;
        let pts: Vec<V2> = (0..sides)
            .map(|k| {
                let angle = TAU * k as f64 / sides as f64;
                let jitter = if k % 2 == 0 { 0.08 } else { -0.08 };
                V2::new(
                    500.0 + (radius + jitter) * angle.cos(),
                    500.0 + (radius - jitter) * angle.sin(),
                )
            })
            .collect();
        let geom = analyze_closed(&pts).expect("closed staircase circle");
        let simplified = circular_primitive(&geom, 0, 0.5).expect("expected circular primitive");
        assert!(simplified.len() < 200);
        assert!(simplified.len() >= 16);
    }
}
