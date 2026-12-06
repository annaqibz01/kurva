//! Narrow-band O(perimeter) linear-light raster coverage refinement.
//!
//! Adjusts smooth G1 interior spline knots against the observed linear-light RGB and alpha
//! transition along `+-1.5 px` normals without disturbing G0 corners, shared junctions,
//! global circle fits, or shared-edge twin bit-identity.

use std::collections::HashMap;

use crate::raster_probe::{
    collect_locked_knots, evaluate_knot_shift, is_global_circle_path, quantize,
};
use crate::vec2::{add, mul, norm, sub, unit};
use kurva_types::{ColorRgb, Point2D, VectorPath};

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
    if !(6.0..=140.0).contains(&len) {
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
    let deltas = collect_knot_deltas(paths, rgba_bytes, &locked, (width, height), max_shift);
    if !deltas.is_empty() {
        apply_knot_deltas(paths, &deltas);
    }

    let mid_cap = (max_shift * 0.75).min(0.22);
    let mid_deltas = collect_midspan_deltas(paths, rgba_bytes, (width, height), mid_cap);
    if !mid_deltas.is_empty() {
        apply_midspan_deltas(paths, &mid_deltas);
    }
}

fn collect_knot_deltas(
    paths: &[VectorPath],
    rgba_bytes: &[u8],
    locked: &HashMap<(i64, i64), bool>,
    (width, height): (usize, usize),
    max_shift: f64,
) -> HashMap<(i64, i64), Point2D<f64>> {
    let mut deltas: HashMap<(i64, i64), Point2D<f64>> = HashMap::new();
    for path in paths {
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
    deltas
}

fn apply_knot_deltas(paths: &mut [VectorPath], deltas: &HashMap<(i64, i64), Point2D<f64>>) {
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

fn collect_midspan_deltas(
    paths: &[VectorPath],
    rgba_bytes: &[u8],
    (width, height): (usize, usize),
    mid_cap: f64,
) -> HashMap<SpanKey, Point2D<f64>> {
    let mut mid_deltas: HashMap<SpanKey, Point2D<f64>> = HashMap::new();
    let max_x = width as f64 - 2.0;
    let max_y = height as f64 - 2.0;

    for path in paths {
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
    mid_deltas
}

fn apply_midspan_deltas(paths: &mut [VectorPath], mid_deltas: &HashMap<SpanKey, Point2D<f64>>) {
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
