//! Linear-light RGBA raster probing and smooth-knot lock detection for raster refinement.

use std::collections::HashMap;

use crate::vec2::{dot, norm, sub, unit};
use kurva_types::{Point2D, VectorPath};

const KEY_SCALE: f64 = 1.0e4;
const LINEAR_DAMPING: f64 = 0.45;
const MIN_STEP_PX: f64 = 0.02;

pub(crate) fn quantize(p: Point2D<f64>) -> (i64, i64) {
    (
        (p.x * KEY_SCALE).round() as i64,
        (p.y * KEY_SCALE).round() as i64,
    )
}

static LINEAR_LUT: std::sync::LazyLock<[f64; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|channel| {
        let x = channel as f64 / 255.0;
        if x <= 0.040_45 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    })
});

#[inline]
fn srgb_to_linear_u8(v: u8) -> f64 {
    LINEAR_LUT[v as usize]
}

pub(crate) fn sample_linear_rgba(
    rgba: &[u8],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
) -> ([f64; 3], f64) {
    if w == 0 || h == 0 {
        return ([0.0; 3], 0.0);
    }
    let cx = x.clamp(0.5, (w as f64 - 0.5).max(0.5));
    let cy = y.clamp(0.5, (h as f64 - 0.5).max(0.5));
    let x0 = (cx - 0.5).floor().clamp(0.0, (w - 1) as f64) as usize;
    let y0 = (cy - 0.5).floor().clamp(0.0, (h - 1) as f64) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (cx - 0.5 - x0 as f64).clamp(0.0, 1.0);
    let ty = (cy - 0.5 - y0 as f64).clamp(0.0, 1.0);

    let read_px = |px: usize, py: usize| -> ([f64; 3], f64) {
        let base = (py * w + px) * 4;
        let r = srgb_to_linear_u8(rgba[base]);
        let g = srgb_to_linear_u8(rgba[base + 1]);
        let b = srgb_to_linear_u8(rgba[base + 2]);
        let a = f64::from(rgba[base + 3]) / 255.0;
        ([r, g, b], a)
    };

    let (c00, a00) = read_px(x0, y0);
    let (c10, a10) = read_px(x1, y0);
    let (c01, a01) = read_px(x0, y1);
    let (c11, a11) = read_px(x1, y1);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let rgb = [
        w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
        w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
        w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2],
    ];
    let alpha = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
    (rgb, alpha)
}

fn dist_sq_lin(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

pub(crate) fn fits_algebraic_circle(
    segments: &[kurva_types::BezierSegment],
) -> Option<(Point2D<f64>, f64)> {
    let n_seg = segments.len();
    if !(4..=8).contains(&n_seg) {
        return None;
    }
    let mut pts = Vec::with_capacity(n_seg * 4);
    for i in 0..n_seg {
        let s = &segments[i];
        let s_next = &segments[(i + 1) % n_seg];
        let chord = sub(s.p3, s.p0);
        let chord_len = norm(chord);
        if !chord_len.is_finite() || chord_len <= 1.0e-6 {
            return None;
        }
        let mid = s.sample(0.5);
        let cross_mid = (mid.x - s.p0.x) * chord.y - (mid.y - s.p0.y) * chord.x;
        let bulge = cross_mid.abs() / chord_len;
        if bulge < 0.03 * chord_len {
            return None;
        }
        let t_in = unit(sub(s.p3, s.p2)).or_else(|| unit(chord))?;
        let t_out = unit(sub(s_next.p1, s_next.p0)).or_else(|| unit(sub(s_next.p3, s_next.p0)))?;
        if dot(t_in, t_out) < 0.85 {
            return None;
        }
        pts.push(s.p0);
        pts.push(s.sample(0.25));
        pts.push(mid);
        pts.push(s.sample(0.75));
    }
    let inv_n = 1.0 / pts.len() as f64;
    let (mx, my) = (
        pts.iter().map(|p| p.x).sum::<f64>() * inv_n,
        pts.iter().map(|p| p.y).sum::<f64>() * inv_n,
    );
    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    let (mut suuu, mut suvv, mut suuv, mut svvv) = (0.0, 0.0, 0.0, 0.0);
    for &p in &pts {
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
    let rhs_u = 0.5 * (suuu + suvv);
    let rhs_v = 0.5 * (suuv + svvv);
    let center = Point2D::new(
        mx + (rhs_u * svv - rhs_v * suv) / det,
        my + (suu * rhs_v - suv * rhs_u) / det,
    );
    if !center.x.is_finite() || !center.y.is_finite() {
        return None;
    }
    let radius = pts.iter().map(|&p| norm(sub(p, center))).sum::<f64>() * inv_n;
    if !radius.is_finite() || radius < 1.5 {
        return None;
    }
    let (mut sum_sq, mut max_dev) = (0.0, 0.0f64);
    for &p in &pts {
        let dev = (norm(sub(p, center)) - radius).abs();
        sum_sq += dev * dev;
        max_dev = max_dev.max(dev);
    }
    let rms_dev = (sum_sq * inv_n).sqrt();
    if max_dev <= (0.045 * radius).max(0.20) && rms_dev <= (0.025 * radius).max(0.12) {
        Some((center, radius))
    } else {
        None
    }
}

pub(crate) fn is_global_circle_path(path: &VectorPath) -> bool {
    path.is_closed && fits_algebraic_circle(&path.segments).is_some()
}

pub(crate) fn collect_locked_knots(
    paths: &[VectorPath],
    width: usize,
    height: usize,
) -> HashMap<(i64, i64), bool> {
    let mut counts: HashMap<(i64, i64), (usize, Option<u8>, bool)> = HashMap::new();
    let max_x = width as f64 - 0.25;
    let max_y = height as f64 - 0.25;

    for path in paths {
        let count = path.segments.len();
        if count == 0 {
            continue;
        }
        for i in 0..count {
            let s_prev = &path.segments[i];
            let p = s_prev.p3;
            let border = p.x <= 0.25 || p.y <= 0.25 || p.x >= max_x || p.y >= max_y;
            let k = quantize(p);
            let entry = counts.entry(k).or_insert((0, None, false));
            entry.0 += 1;
            if entry.1.is_some_and(|c| c != path.color_id) && entry.0 >= 3 {
                entry.2 = true;
            } else if entry.1.is_none() {
                entry.1 = Some(path.color_id);
            }
            if border {
                entry.2 = true;
            }
            if i + 1 < count || path.is_closed {
                let s_next = &path.segments[(i + 1) % count];
                let t_in =
                    unit(sub(s_prev.p3, s_prev.p2)).or_else(|| unit(sub(s_prev.p3, s_prev.p0)));
                let t_out =
                    unit(sub(s_next.p1, s_next.p0)).or_else(|| unit(sub(s_next.p3, s_next.p0)));
                if let (Some(a), Some(b)) = (t_in, t_out) {
                    if dot(a, b) < 0.90 {
                        entry.2 = true;
                    }
                } else {
                    entry.2 = true;
                }
            } else {
                entry.2 = true;
            }
        }
    }

    counts
        .into_iter()
        .map(|(k, (occ, _, locked))| (k, locked || occ >= 3))
        .collect()
}

pub(crate) fn evaluate_knot_shift(
    q: Point2D<f64>,
    tangent: Point2D<f64>,
    rgba: &[u8],
    w: usize,
    h: usize,
    max_shift: f64,
) -> Option<Point2D<f64>> {
    // Leftward normal of tangent `(tx, ty)` in image coords (`+y` down) is `(ty, -tx)`.
    let normal = Point2D::new(tangent.y, -tangent.x);
    let (in_rgb, in_a) =
        sample_linear_rgba(rgba, w, h, q.x + 1.15 * normal.x, q.y + 1.15 * normal.y);
    let (out_rgb, out_a) =
        sample_linear_rgba(rgba, w, h, q.x - 1.15 * normal.x, q.y - 1.15 * normal.y);
    let (mid_rgb, mid_a) = sample_linear_rgba(rgba, w, h, q.x, q.y);

    // Thin corridor guard: verify opposing side 1.5 px further matches without crossing another wall.
    let (in_far_rgb, in_far_a) =
        sample_linear_rgba(rgba, w, h, q.x + 1.6 * normal.x, q.y + 1.6 * normal.y);
    let (out_far_rgb, out_far_a) =
        sample_linear_rgba(rgba, w, h, q.x - 1.6 * normal.x, q.y - 1.6 * normal.y);

    let shift = if (in_a - out_a).abs() >= 0.40 {
        if (in_a - in_far_a).abs() > 0.35 || (out_a - out_far_a).abs() > 0.35 {
            return None;
        }
        (mid_a - 0.5) * (out_a - in_a).signum()
    } else if in_a >= 0.85 && out_a >= 0.85 {
        let ab = [
            out_rgb[0] - in_rgb[0],
            out_rgb[1] - in_rgb[1],
            out_rgb[2] - in_rgb[2],
        ];
        let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        if ab_sq < 0.015
            || dist_sq_lin(in_rgb, in_far_rgb) > 0.12 * ab_sq
            || dist_sq_lin(out_rgb, out_far_rgb) > 0.12 * ab_sq
        {
            return None;
        }
        let ac = [
            mid_rgb[0] - in_rgb[0],
            mid_rgb[1] - in_rgb[1],
            mid_rgb[2] - in_rgb[2],
        ];
        let proj = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_sq;
        let perp = [
            in_rgb[0] + proj * ab[0] - mid_rgb[0],
            in_rgb[1] + proj * ab[1] - mid_rgb[1],
            in_rgb[2] + proj * ab[2] - mid_rgb[2],
        ];
        if (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]) > 0.15 * ab_sq {
            return None;
        }
        let alpha_in = (1.0 - proj).clamp(0.0, 1.0);
        -(alpha_in - 0.5)
    } else {
        return None;
    };

    let damped = (shift * LINEAR_DAMPING).clamp(-max_shift, max_shift);
    if damped.abs() < MIN_STEP_PX || !damped.is_finite() {
        return None;
    }
    Some(crate::vec2::mul(normal, damped))
}
