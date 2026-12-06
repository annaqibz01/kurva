//! Downstream vector fit quality diagnostics for the bounded critic loop.

use std::collections::BTreeMap;

use crate::vec2::{norm, sub};
use kurva_types::{FitQualityReport, PathDiagnostic, Point2D, SimplifiedPolyline, VectorPath};

/// Evaluates fitted vector paths to detect fragmented spans and thin boundary slivers.
pub(crate) fn build_quality_report(
    polylines: &[SimplifiedPolyline],
    paths: &[VectorPath],
) -> FitQualityReport {
    let mut diagnostics = Vec::with_capacity(paths.len());
    let mut total_segments = 0_usize;
    let mut per_color_slivers: BTreeMap<u8, (usize, usize, f64, f64)> = BTreeMap::new();
    let mut long_curves = 0_usize;
    let mut dense_curves = 0_usize;

    for path in paths {
        let segment_count = path.segments.len();
        total_segments += segment_count;
        let (enclosed_area, perimeter) = measure_path_area_and_perim(path);
        let span_density = segment_count as f64 / perimeter.max(1.0);
        let elongated = if enclosed_area > 1.0e-9 {
            (perimeter * perimeter / enclosed_area) > 58.0
        } else {
            perimeter > 4.0
        };
        let is_thin_sliver = path.is_closed
            && ((enclosed_area < 12.0 && segment_count <= 8 && elongated)
                || (enclosed_area < 85.0
                    && (perimeter * perimeter / enclosed_area.max(1e-6)) > 65.0));

        if perimeter > 12.0 {
            long_curves += 1;
            if span_density > 0.35 && segment_count >= 10 {
                dense_curves += 1;
            }
        }

        let entry = per_color_slivers
            .entry(path.color_id)
            .or_insert((0, 0, 0.0, 0.0));
        entry.0 += 1;
        entry.2 += enclosed_area;
        if is_thin_sliver {
            entry.1 += 1;
            entry.3 += enclosed_area;
        }

        diagnostics.push(PathDiagnostic {
            color_id: path.color_id,
            segment_count,
            enclosed_area,
            perimeter,
            span_density,
            is_thin_sliver,
        });
    }

    let flagged_sliver_colors: Vec<u8> = per_color_slivers
        .into_iter()
        .filter_map(|(color_id, (total, slivers, total_area, sliver_area))| {
            let all_slivers = total > 0 && total == slivers;
            let mostly_slivers = total >= 4
                && slivers * 4 >= total * 3
                && total_area > 0.0
                && sliver_area >= 0.70 * total_area;
            (all_slivers || mostly_slivers).then_some(color_id)
        })
        .collect();

    let excessive_span_ratio = if long_curves > 0 {
        dense_curves as f64 / long_curves as f64
    } else {
        0.0
    };

    let max_residual = compute_max_residual(polylines, paths);

    FitQualityReport {
        path_diagnostics: diagnostics,
        total_segments,
        max_residual,
        vis_rmse: 0.0,
        flagged_sliver_colors,
        excessive_span_ratio,
    }
}

fn compute_max_residual(polylines: &[SimplifiedPolyline], paths: &[VectorPath]) -> f64 {
    const SAMPLES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mut max_res = 0.0_f64;

    if polylines.len() == paths.len() {
        for (poly, path) in polylines.iter().zip(paths.iter()) {
            let res = polyline_to_path_max_dist(poly, path, &SAMPLES);
            if res > max_res {
                max_res = res;
            }
        }
        return max_res;
    }

    for poly in polylines {
        for path in paths.iter().filter(|p| p.color_id == poly.color_id) {
            let res = polyline_to_path_max_dist(poly, path, &SAMPLES);
            if res > max_res {
                max_res = res;
            }
        }
    }
    max_res
}

fn polyline_to_path_max_dist(poly: &SimplifiedPolyline, path: &VectorPath, samples: &[f64]) -> f64 {
    if path.segments.is_empty() {
        return 0.0;
    }
    let mut worst = 0.0_f64;
    for &pt in &poly.points {
        if !pt.x.is_finite() || !pt.y.is_finite() {
            continue;
        }
        let mut best_sq = f64::INFINITY;
        for seg in &path.segments {
            for &t in samples {
                let s: Point2D<f64> = seg.sample(t);
                if !s.x.is_finite() || !s.y.is_finite() {
                    continue;
                }
                let d_sq = pt.distance_squared(s);
                if d_sq < best_sq {
                    best_sq = d_sq;
                }
            }
        }
        if best_sq.is_finite() {
            worst = worst.max(best_sq.sqrt());
        }
    }
    worst
}

fn measure_path_area_and_perim(path: &VectorPath) -> (f64, f64) {
    if path.segments.is_empty() {
        return (0.0, 0.0);
    }
    let mut poly = Vec::with_capacity(path.segments.len() * 4 + 1);
    for seg in &path.segments {
        poly.push(seg.p0);
        poly.push(seg.sample(0.25));
        poly.push(seg.sample(0.5));
        poly.push(seg.sample(0.75));
    }
    if let Some(last) = path.segments.last() {
        poly.push(last.p3);
    }

    let mut perim = 0.0_f64;
    let mut signed_twice = 0.0_f64;
    for w in poly.windows(2) {
        perim += norm(sub(w[1], w[0]));
        signed_twice += w[0].x * w[1].y - w[0].y * w[1].x;
    }
    if path.is_closed {
        if let (Some(&first), Some(&last)) = (poly.first(), poly.last()) {
            signed_twice += last.x * first.y - last.y * first.x;
        }
    }
    ((0.5 * signed_twice).abs(), perim)
}
