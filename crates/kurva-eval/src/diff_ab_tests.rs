//! Differential A/B test comparing legacy `v1` and `v2` `VectorGraph` pipelines
//! on `precision_geometry` fixtures.

use kurva_color::{QuantizeOptions, DEFAULT_AUTO_MAX_COLORS};

use crate::corpus::{generate_corpus, CorpusCase, CorpusCategory};
use crate::metrics::compute_metrics;
use crate::rasterizer::rasterize_paths;

fn eval_v1(case: &CorpusCase) -> (f64, f64, usize) {
    let opts = QuantizeOptions {
        max_colors: DEFAULT_AUTO_MAX_COLORS,
        auto_colors: true,
    };
    let qres =
        kurva_color::quantize_rgba(&case.image.data, case.image.width, case.image.height, opts)
            .expect("quantize_rgba");
    let contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
        .expect("extract_contours_with_rgba");
    let polylines = kurva_poly::simplify_contours(
        &contours,
        qres.auto_tuning.epsilon,
        qres.auto_tuning.corner_threshold,
    )
    .expect("simplify_contours");
    let paths = kurva_fit::fit_polylines(&polylines, qres.auto_tuning.error_threshold)
        .expect("fit_polylines");
    let svg = kurva_svg::render_svg(
        &paths,
        &qres.raster.palette,
        qres.raster.width,
        qres.raster.height,
    )
    .expect("render_svg");
    let bg = if qres.diagnostics.has_transparency {
        [0, 0, 0, 0]
    } else {
        [255, 255, 255, 255]
    };
    let rendered = rasterize_paths(
        &paths,
        &qres.raster.palette,
        case.image.width,
        case.image.height,
        bg,
    )
    .expect("rasterize_paths");
    let m = compute_metrics(&case.image, &rendered, &paths, svg.len(), 0.0);
    (m.oklab_de95, m.vis_rmse, m.segment_count)
}

#[test]
fn diff_ab_precision_geometry_v1_vs_v2() {
    let cases: Vec<_> = generate_corpus(false)
        .into_iter()
        .filter(|c| c.category == CorpusCategory::PrecisionGeometry)
        .collect();
    assert!(!cases.is_empty());

    let mut sum_v1_de95 = 0.0;
    let mut sum_v2_de95 = 0.0;
    for case in &cases {
        let (v1_de, v1_rmse, v1_segs) = eval_v1(case);
        let rep = crate::report::evaluate_case(case).expect("evaluate_case");
        let (v2_de, v2_rmse, v2_segs) = (rep.oklab_de95, rep.vis_rmse, rep.segment_count);
        let delta_pct = ((v2_de - v1_de) / v1_de.max(1.0e-9)) * 100.0;
        eprintln!(
            "{:<24} v1_dE95={:.5} v2_dE95={:.5} delta={:+.2}% | rmse {:.3}->{:.3} | segs {}->{}",
            case.id, v1_de, v2_de, delta_pct, v1_rmse, v2_rmse, v1_segs, v2_segs
        );
        sum_v1_de95 += v1_de;
        sum_v2_de95 += v2_de;
    }
    let agg_delta_pct = ((sum_v2_de95 - sum_v1_de95) / sum_v1_de95.max(1.0e-9)) * 100.0;
    eprintln!(
        "AGGREGATE precision_geometry: v1_dE95={:.5} v2_dE95={:.5} delta={:+.2}%",
        sum_v1_de95 / cases.len() as f64,
        sum_v2_de95 / cases.len() as f64,
        agg_delta_pct
    );
    assert!(
        agg_delta_pct <= 1.0,
        "precision_geometry aggregate delta_dE95%={agg_delta_pct:+.2}% exceeds +1.0%"
    );
}

#[test]
fn diff_ab_smooth_gradients_v1_vs_v2() {
    let cases: Vec<_> = generate_corpus(false)
        .into_iter()
        .filter(|c| c.category == CorpusCategory::SmoothGradients)
        .collect();
    assert!(!cases.is_empty());

    let mut sum_v1_de95 = 0.0;
    let mut sum_v2_de95 = 0.0;
    for case in &cases {
        let (v1_de, v1_rmse, v1_segs) = eval_v1(case);
        let rep = crate::report::evaluate_case(case).expect("evaluate_case");
        let (v2_de, v2_rmse, v2_segs) = (rep.oklab_de95, rep.vis_rmse, rep.segment_count);
        let delta_pct = ((v2_de - v1_de) / v1_de.max(1.0e-9)) * 100.0;
        eprintln!(
            "{:<24} v1_dE95={:.5} v2_dE95={:.5} delta={:+.2}% | rmse {:.3}->{:.3} | segs {}->{}",
            case.id, v1_de, v2_de, delta_pct, v1_rmse, v2_rmse, v1_segs, v2_segs
        );
        sum_v1_de95 += v1_de;
        sum_v2_de95 += v2_de;
    }
    let agg_delta_pct = ((sum_v2_de95 - sum_v1_de95) / sum_v1_de95.max(1.0e-9)) * 100.0;
    eprintln!(
        "AGGREGATE smooth_gradients: v1_dE95={:.5} v2_dE95={:.5} delta={:+.2}%",
        sum_v1_de95 / cases.len() as f64,
        sum_v2_de95 / cases.len() as f64,
        agg_delta_pct
    );
    assert!(
        agg_delta_pct <= 1.0,
        "smooth_gradients aggregate delta_dE95%={agg_delta_pct:+.2}% exceeds +1.0%"
    );
}
