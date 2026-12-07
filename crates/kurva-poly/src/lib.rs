//! Polygon simplification stage: subpixel contours in, simplified polylines out.
//!
//! AEGIS-v2 (Anchored Edge Geometric Invariant Simplification) converts each closed
//! raster contour into a watertight polyline that keeps every G0 cusp and removes
//! pixel noise inside a clearance-bounded tolerance tube.
#![forbid(unsafe_code)]

mod bilateral_sym;
mod bilateral_sym_axis;
mod clearance;
pub mod corner_features;
mod corner_oklab;
mod curvature;
mod dp;
mod engine;
mod error;
mod geometry;
mod graph_simplify;
mod junction;
mod micro_corner;
mod periodic;
mod polyfit_corner;
mod polyfit_cost;
mod polyfit_dp;
mod precollapse;
pub mod primitives_fit;
#[cfg(test)]
mod primitives_fit_tests;
mod primitives_shapes;
mod regularity;
mod regularity_collinear;
mod regularity_sym;
pub mod tiny_mlp_corner;
mod view;
mod visibility;

pub use error::PolyError;
pub use graph_simplify::simplify_graph;

use kurva_types::{Point2D, RawContour, SimplifiedPolyline};

use crate::geometry::V2;

/// Minimum number of distinct vertices a closed contour needs to form a polygon.
const MIN_LOOP_VERTICES: usize = 3;
/// Consecutive vertices closer than this distance are treated as duplicates.
const DEDUP_TOLERANCE: f64 = 1.0e-9;

/// Simplify every contour with the same tolerance and corner classification threshold.
pub fn simplify_contours(
    contours: &[RawContour],
    epsilon: f64,
    corner_threshold_deg: f64,
) -> Result<Vec<SimplifiedPolyline>, PolyError> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(PolyError::InvalidParameter("epsilon"));
    }
    if !corner_threshold_deg.is_finite()
        || corner_threshold_deg <= 0.0
        || corner_threshold_deg > 180.0
    {
        return Err(PolyError::InvalidParameter("corner_threshold_deg"));
    }

    let prepared: Vec<(u8, bool, Vec<V2>)> = contours
        .iter()
        .filter_map(|contour| {
            let pts = to_points(contour);
            (pts.len() >= MIN_LOOP_VERTICES).then_some((contour.color_id, contour.is_hole, pts))
        })
        .collect();

    let junctions = junction::detect_triple_junctions(
        prepared
            .iter()
            .map(|(color_id, _, pts)| (*color_id, pts.as_slice())),
    );

    let total_verts: usize = prepared.iter().map(|(_, _, pts)| pts.len()).sum();
    let threads = if prepared.len() >= 8 && total_verts >= 512 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8).min(prepared.len()))
            .unwrap_or(1)
    } else {
        1
    };

    if threads <= 1 {
        let mut out = Vec::with_capacity(prepared.len());
        for item in prepared {
            if let Some(poly) = simplify_one(item, epsilon, corner_threshold_deg, &junctions)? {
                out.push(poly);
            }
        }
        return Ok(out);
    }

    // Sort work indices descending by vertex count for balanced dynamic/chunked scheduling
    // while mapping outputs back to original index slots to preserve exact order.
    let mut work_order: Vec<usize> = (0..prepared.len()).collect();
    work_order.sort_unstable_by(|&a, &b| prepared[b].2.len().cmp(&prepared[a].2.len()));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut slots: Vec<Option<SimplifiedPolyline>> = vec![None; prepared.len()];

    let result: Result<(), PolyError> = std::thread::scope(|scope| {
        let prepared_ref = &prepared;
        let junctions_ref = &junctions;
        let order_ref = &work_order;
        let next_ref = &next_idx;

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(scope.spawn(
                move || -> Result<Vec<(usize, Option<SimplifiedPolyline>)>, PolyError> {
                    let mut local = Vec::new();
                    loop {
                        let pos = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if pos >= order_ref.len() {
                            break;
                        }
                        let orig_idx = order_ref[pos];
                        let (color_id, is_hole, ref pts) = prepared_ref[orig_idx];
                        let poly = simplify_one_borrowed(
                            color_id,
                            is_hole,
                            pts,
                            epsilon,
                            corner_threshold_deg,
                            junctions_ref,
                        )?;
                        local.push((orig_idx, poly));
                    }
                    Ok(local)
                },
            ));
        }
        for handle in handles {
            let chunk = handle
                .join()
                .map_err(|_| PolyError::Internal(String::from("worker thread panicked")))??;
            for (idx, poly) in chunk {
                slots[idx] = poly;
            }
        }
        Ok(())
    });
    result?;

    Ok(slots.into_iter().flatten().collect())
}

fn simplify_one(
    (color_id, is_hole, mut pts): (u8, bool, Vec<V2>),
    epsilon: f64,
    corner_threshold_deg: f64,
    junctions: &std::collections::HashSet<(i64, i64)>,
) -> Result<Option<SimplifiedPolyline>, PolyError> {
    let area = geometry::signed_area(&pts);
    if (!is_hole && area < 0.0) || (is_hole && area > 0.0) {
        pts.reverse();
    }
    finish_simplify(
        color_id,
        is_hole,
        &pts,
        epsilon,
        corner_threshold_deg,
        junctions,
    )
}

fn simplify_one_borrowed(
    color_id: u8,
    is_hole: bool,
    raw_pts: &[V2],
    epsilon: f64,
    corner_threshold_deg: f64,
    junctions: &std::collections::HashSet<(i64, i64)>,
) -> Result<Option<SimplifiedPolyline>, PolyError> {
    let area = geometry::signed_area(raw_pts);
    if (!is_hole && area < 0.0) || (is_hole && area > 0.0) {
        let mut pts = raw_pts.to_vec();
        pts.reverse();
        finish_simplify(
            color_id,
            is_hole,
            &pts,
            epsilon,
            corner_threshold_deg,
            junctions,
        )
    } else {
        finish_simplify(
            color_id,
            is_hole,
            raw_pts,
            epsilon,
            corner_threshold_deg,
            junctions,
        )
    }
}

fn finish_simplify(
    color_id: u8,
    is_hole: bool,
    pts: &[V2],
    epsilon: f64,
    corner_threshold_deg: f64,
    junctions: &std::collections::HashSet<(i64, i64)>,
) -> Result<Option<SimplifiedPolyline>, PolyError> {
    let raw_abs_area = geometry::signed_area(pts).abs();
    if raw_abs_area < 0.75 && perimeter(pts) < 4.0 {
        return Ok(None);
    }
    let locked = junction::locked_mask(pts, junctions);
    let outcome = engine::simplify_loop(pts, epsilon, corner_threshold_deg, &locked)?;
    let mut out_pts = outcome.points;
    let mut corner_indices = outcome.corner_indices;
    let out_area = geometry::signed_area(&out_pts);
    let abs_area = out_area.abs();
    if abs_area < MIN_MICRO_AREA {
        let perim = perimeter(&out_pts);
        let is_thin_stroke =
            abs_area > geometry::EPS && (perim * perim / abs_area) > MIN_ELONGATED_RATIO;
        if !is_thin_stroke {
            return Ok(None);
        }
    }
    if (!is_hole && out_area < 0.0) || (is_hole && out_area > 0.0) {
        out_pts.reverse();
        let count = out_pts.len();
        for idx in &mut corner_indices {
            *idx = count - 1 - *idx;
        }
        corner_indices.sort_unstable();
    }
    Ok(Some(to_polyline(color_id, out_pts, corner_indices)))
}

const MIN_MICRO_AREA: f64 = 1.35;
const MIN_ELONGATED_RATIO: f64 = 45.0;

fn perimeter(pts: &[V2]) -> f64 {
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let next = (i + 1) % pts.len();
        sum += pts[i].distance(pts[next]);
    }
    sum
}

fn to_polyline(color_id: u8, points: Vec<V2>, corner_indices: Vec<usize>) -> SimplifiedPolyline {
    SimplifiedPolyline {
        color_id,
        points: points
            .iter()
            .map(|point| Point2D::new(point.x, point.y))
            .collect(),
        corner_indices,
        is_closed: true,
    }
}

/// Read subpixel f64 coordinates, dropping non-finite values and near-duplicates.
fn to_points(contour: &RawContour) -> Vec<V2> {
    let mut pts: Vec<V2> = Vec::with_capacity(contour.points.len());
    for point in &contour.points {
        if !point.x.is_finite() || !point.y.is_finite() {
            continue;
        }
        let candidate = V2::new(point.x, point.y);
        if pts
            .last()
            .is_none_or(|prev| prev.distance(candidate) > DEDUP_TOLERANCE)
        {
            pts.push(candidate);
        }
    }
    if pts.len() > 1 && pts[0].distance(pts[pts.len() - 1]) <= DEDUP_TOLERANCE {
        pts.pop();
    }
    pts
}

#[cfg(test)]
mod bilateral_sym_tests;
#[cfg(test)]
mod tests;
