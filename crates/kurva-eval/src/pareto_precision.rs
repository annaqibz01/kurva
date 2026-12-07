//! Corner C0 F1-score and Mean Tangent Angle Error evaluation on synthetic ground-truth suites.

use kurva_types::{BezierSegment, Point2D};

fn seg_tangent_at(seg: &BezierSegment, t: f64) -> Option<Point2D<f64>> {
    let u = 1.0 - t;
    let dx = 3.0
        * (u * u * (seg.p1.x - seg.p0.x)
            + 2.0 * u * t * (seg.p2.x - seg.p1.x)
            + t * t * (seg.p3.x - seg.p2.x));
    let dy = 3.0
        * (u * u * (seg.p1.y - seg.p0.y)
            + 2.0 * u * t * (seg.p2.y - seg.p1.y)
            + t * t * (seg.p3.y - seg.p2.y));
    let len = dx.hypot(dy);
    (len > 1.0e-9 && len.is_finite()).then(|| Point2D::new(dx / len, dy / len))
}

/// Evaluates `mean_tangent_angle_error_deg` and `corner_c0_f1` against ground-truth
/// curves and ground-truth `C0` corner positions.
pub fn compute_corner_tangent_precision(
    expected_segs: &[BezierSegment],
    predicted_segs: &[BezierSegment],
    gt_corners: &[Point2D<f64>],
    pred_corners: &[Point2D<f64>],
) -> (f64, f64) {
    let mut err_sum = 0.0f64;
    let mut err_cnt = 0usize;
    for ps in predicted_segs {
        for k in 0..4 {
            let t = (k as f64 + 0.5) / 4.0;
            let p = ps.sample(t);
            let Some(tp) = seg_tangent_at(ps, t) else {
                continue;
            };
            let mut best_d = f64::INFINITY;
            let mut best_te = None;
            for es in expected_segs {
                for ek in 0..8 {
                    let et = (ek as f64 + 0.5) / 8.0;
                    let d = p.distance_squared(es.sample(et));
                    if d < best_d {
                        best_d = d;
                        best_te = seg_tangent_at(es, et);
                    }
                }
            }
            if let Some(te) = best_te {
                let cos_a = (tp.x * te.x + tp.y * te.y).abs().clamp(0.0, 1.0);
                err_sum += cos_a.acos().to_degrees();
                err_cnt += 1;
            }
        }
    }
    let mean_tan_err = if err_cnt > 0 {
        err_sum / err_cnt as f64
    } else {
        0.0
    };

    let f1 = if gt_corners.is_empty() && pred_corners.is_empty() {
        1.0
    } else if gt_corners.is_empty() || pred_corners.is_empty() {
        0.0
    } else {
        let mut matched_gt = vec![false; gt_corners.len()];
        let mut tp = 0usize;
        for &pc in pred_corners {
            if let Some((gi, _)) = gt_corners
                .iter()
                .enumerate()
                .filter(|(i, _)| !matched_gt[*i])
                .min_by(|a, b| {
                    pc.distance_squared(*a.1)
                        .total_cmp(&pc.distance_squared(*b.1))
                })
            {
                if pc.distance(gt_corners[gi]) <= 2.5 {
                    matched_gt[gi] = true;
                    tp += 1;
                }
            }
        }
        let prec = tp as f64 / pred_corners.len() as f64;
        let rec = tp as f64 / gt_corners.len() as f64;
        if prec + rec > 0.0 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        }
    };
    (mean_tan_err, f1)
}
