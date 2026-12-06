//! Narrow-band O(perimeter) linear-light raster coverage refinement.
//!
//! Adjusts smooth G1 interior spline knots against the observed linear-light RGB and alpha
//! transition along `+-1.5 px` normals without disturbing G0 corners, shared junctions,
//! global circle fits, or shared-edge twin bit-identity.

use std::collections::HashMap;

use crate::vec2::{add, dot, mul, norm, sub, unit};
use kurva_types::{ColorRgb, Point2D, VectorPath};

const KEY_SCALE: f64 = 1.0e4;
const LINEAR_DAMPING: f64 = 0.45;
const MIN_STEP_PX: f64 = 0.02;

fn quantize(p: Point2D<f64>) -> (i64, i64) {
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

fn sample_linear_rgba(rgba: &[u8], w: usize, h: usize, x: f64, y: f64) -> ([f64; 3], f64) {
    let cx = x.clamp(0.0, (w - 1) as f64);
    let cy = y.clamp(0.0, (h - 1) as f64);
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

fn is_global_circle_path(path: &VectorPath) -> bool {
    path.is_closed
        && path.segments.len() >= 4
        && path.segments.len() <= 8
        && path.segments.iter().all(|s| norm(sub(s.p3, s.p0)) >= 36.0)
}

fn collect_locked_knots(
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

fn evaluate_knot_shift(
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
    Some(mul(normal, damped))
}

type SpanKey = ((i64, i64), (i64, i64), (i64, i64));

fn canonical_span_key(seg: &kurva_types::BezierSegment) -> SpanKey {
    let k0 = quantize(seg.p0);
    let k3 = quantize(seg.p3);
    let km = quantize(seg.sample(0.5));
    if k0 <= k3 {
        (k0, k3, km)
    } else {
        (k3, k0, km)
    }
}

fn is_curved_span(seg: &kurva_types::BezierSegment) -> bool {
    let chord = sub(seg.p3, seg.p0);
    let len = norm(chord);
    if len < 6.0 || len > 140.0 {
        return false;
    }
    let e1 = norm(sub(seg.p1, add(seg.p0, mul(chord, 1.0 / 3.0))));
    let e2 = norm(sub(seg.p2, add(seg.p0, mul(chord, 2.0 / 3.0))));
    e1 + e2 > 0.15
}

/// Refines smooth interior curve knots and curved span handles against physical linear-light RGBA pixel coverage.
///
/// Evaluates quantized knots and canonical span midpoints once per physical location so twin edges move identically.
pub fn refine_paths_against_raster(
    paths: &mut [VectorPath],
    rgba_bytes: &[u8],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    max_shift: f64,
) {
    if width < 3
        || height < 3
        || max_shift <= 0.0
        || palette.is_empty()
        || paths.is_empty()
        || rgba_bytes.len() != width.saturating_mul(height).saturating_mul(4)
    {
        return;
    }

    let locked = collect_locked_knots(paths, width, height);
    let mut deltas: HashMap<(i64, i64), Point2D<f64>> = HashMap::new();

    for path in paths.iter() {
        if is_global_circle_path(path) || path.segments.is_empty() {
            continue;
        }
        let count = path.segments.len();
        for i in 0..count {
            if !path.is_closed && i + 1 == count {
                continue;
            }
            let s_prev = &path.segments[i];
            let s_next = &path.segments[(i + 1) % count];
            let len_prev = norm(sub(s_prev.p3, s_prev.p0));
            let len_next = norm(sub(s_next.p3, s_next.p0));
            if len_prev < 2.5 || len_next < 2.5 || len_prev > 96.0 || len_next > 96.0 {
                continue;
            }
            let q_key = quantize(s_prev.p3);
            if locked.get(&q_key).copied().unwrap_or(true) || deltas.contains_key(&q_key) {
                continue;
            }
            let Some(tangent) =
                unit(sub(s_prev.p3, s_prev.p2)).or_else(|| unit(sub(s_prev.p3, s_prev.p0)))
            else {
                continue;
            };
            if let Some(delta) =
                evaluate_knot_shift(s_prev.p3, tangent, rgba_bytes, width, height, max_shift)
            {
                deltas.insert(q_key, delta);
            }
        }
    }

    if !deltas.is_empty() {
        for path in paths.iter_mut() {
            if is_global_circle_path(path) || path.segments.is_empty() {
                continue;
            }
            for seg in &mut path.segments {
                if let Some(&d0) = deltas.get(&quantize(seg.p0)) {
                    seg.p0 = add(seg.p0, d0);
                    seg.p1 = add(seg.p1, mul(d0, 0.5));
                }
                if let Some(&d3) = deltas.get(&quantize(seg.p3)) {
                    seg.p3 = add(seg.p3, d3);
                    seg.p2 = add(seg.p2, mul(d3, 0.5));
                }
            }
        }
    }

    // Mid-span curved handle alignment against linear-light pixel coverage.
    let mut mid_deltas: HashMap<SpanKey, Point2D<f64>> = HashMap::new();
    let max_x = width as f64 - 2.0;
    let max_y = height as f64 - 2.0;
    let mid_cap = (max_shift * 0.75).min(0.22);

    for path in paths.iter() {
        if is_global_circle_path(path) || path.segments.is_empty() {
            continue;
        }
        for seg in &path.segments {
            if !is_curved_span(seg) {
                continue;
            }
            let mid = seg.sample(0.5);
            if mid.x <= 2.0 || mid.y <= 2.0 || mid.x >= max_x || mid.y >= max_y {
                continue;
            }
            let key = canonical_span_key(seg);
            if mid_deltas.contains_key(&key) {
                continue;
            }
            // Tangent of cubic Bezier at t = 0.5 is proportional to (p2 + p3 - p0 - p1).
            let tan_vec = sub(add(seg.p2, seg.p3), add(seg.p0, seg.p1));
            let Some(tangent) = unit(tan_vec).or_else(|| unit(sub(seg.p3, seg.p0))) else {
                continue;
            };
            if let Some(delta) =
                evaluate_knot_shift(mid, tangent, rgba_bytes, width, height, mid_cap)
            {
                mid_deltas.insert(key, delta);
            }
        }
    }

    if !mid_deltas.is_empty() {
        for path in paths.iter_mut() {
            if is_global_circle_path(path) || path.segments.is_empty() {
                continue;
            }
            for seg in &mut path.segments {
                if !is_curved_span(seg) {
                    continue;
                }
                if let Some(&d_mid) = mid_deltas.get(&canonical_span_key(seg)) {
                    let handle_shift = mul(d_mid, 4.0 / 3.0);
                    seg.p1 = add(seg.p1, handle_shift);
                    seg.p2 = add(seg.p2, handle_shift);
                }
            }
        }
    }
}
