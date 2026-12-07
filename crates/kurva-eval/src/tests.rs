//! Deterministic mathematical invariant and regression-gate tests for `kurva-eval`.

use std::collections::BTreeMap;

use kurva_types::{BezierSegment, Point2D, VectorPath};

use crate::green_area::{
    cell_coverage, flatten_vector_path, signed_cell_area, DEFAULT_FLATNESS_TOL,
};
use crate::report::{compare_reports, CategorySummary, EvalReport};

#[test]
fn unit_square_and_subpixel_triangle_coverage_exact() {
    let square = vec![
        (Point2D::new(0.0, 0.0), Point2D::new(1.0, 0.0)),
        (Point2D::new(1.0, 0.0), Point2D::new(1.0, 1.0)),
        (Point2D::new(1.0, 1.0), Point2D::new(0.0, 1.0)),
        (Point2D::new(0.0, 1.0), Point2D::new(0.0, 0.0)),
    ];
    let sq_cov = cell_coverage(&square, 0, 0);
    assert!((sq_cov - 1.0).abs() < 1.0e-6, "sq_cov={sq_cov}");

    // Right triangle covering lower-right half of [2, 3] x [4, 5] -> area 0.5
    let tri = vec![
        (Point2D::new(2.0, 4.0), Point2D::new(3.0, 4.0)),
        (Point2D::new(3.0, 4.0), Point2D::new(3.0, 5.0)),
        (Point2D::new(3.0, 5.0), Point2D::new(2.0, 4.0)),
    ];
    let tri_cov = cell_coverage(&tri, 2, 4);
    assert!((tri_cov - 0.5).abs() < 1.0e-6, "tri_cov={tri_cov}");

    // Subpixel triangle inside [0, 1] x [0, 1]: (0.2, 0.2), (0.8, 0.2), (0.5, 0.7)
    // Base = 0.6, Height = 0.5 -> Area = 0.15
    let sub_tri = vec![
        (Point2D::new(0.2, 0.2), Point2D::new(0.8, 0.2)),
        (Point2D::new(0.8, 0.2), Point2D::new(0.5, 0.7)),
        (Point2D::new(0.5, 0.7), Point2D::new(0.2, 0.2)),
    ];
    let sub_cov = cell_coverage(&sub_tri, 0, 0);
    assert!((sub_cov - 0.15).abs() < 1.0e-6, "sub_cov={sub_cov}");
}

#[test]
fn reversal_equivariance_flips_sign_and_preserves_coverage() {
    let seg_fwd = BezierSegment {
        p0: Point2D::new(0.1, 0.2),
        p1: Point2D::new(0.9, 0.1),
        p2: Point2D::new(0.95, 0.9),
        p3: Point2D::new(0.2, 0.85),
    };
    let seg_rev = BezierSegment {
        p0: seg_fwd.p3,
        p1: seg_fwd.p2,
        p2: seg_fwd.p1,
        p3: seg_fwd.p0,
    };
    let path_fwd = VectorPath {
        color_id: 0,
        segments: vec![seg_fwd],
        is_closed: true,
    };
    let path_rev = VectorPath {
        color_id: 0,
        segments: vec![seg_rev],
        is_closed: true,
    };

    let flat_fwd = flatten_vector_path(&path_fwd, DEFAULT_FLATNESS_TOL).expect("flatten fwd");
    let flat_rev = flatten_vector_path(&path_rev, DEFAULT_FLATNESS_TOL).expect("flatten rev");

    let signed_fwd = signed_cell_area(&flat_fwd, 0, 0);
    let signed_rev = signed_cell_area(&flat_rev, 0, 0);
    assert!(
        (signed_fwd + signed_rev).abs() < 1.0e-6,
        "signed_fwd={signed_fwd}, signed_rev={signed_rev}"
    );
    let cov_fwd = cell_coverage(&flat_fwd, 0, 0);
    let cov_rev = cell_coverage(&flat_rev, 0, 0);
    assert!((cov_fwd - cov_rev).abs() < 1.0e-6);
}

#[test]
fn finite_guards_reject_non_finite_coordinates() {
    let bad = VectorPath {
        color_id: 0,
        segments: vec![BezierSegment {
            p0: Point2D::new(f64::NAN, 0.0),
            p1: Point2D::new(1.0, 0.0),
            p2: Point2D::new(1.0, 1.0),
            p3: Point2D::new(0.0, 1.0),
        }],
        is_closed: true,
    };
    assert!(flatten_vector_path(&bad, DEFAULT_FLATNESS_TOL).is_err());
}

#[test]
fn quick_corpus_is_bit_identical_across_runs() {
    use crate::corpus::{generate_corpus, CorpusCategory};
    use crate::report::evaluate_case;

    let cases = generate_corpus(true);
    assert_eq!(cases.len(), 8);
    for case in &cases {
        if cfg!(debug_assertions) && case.category == CorpusCategory::Stress2048 {
            continue;
        }
        let m1 = evaluate_case(case).expect("eval 1");
        let m2 = evaluate_case(case).expect("eval 2");
        assert_eq!(m1.vis_rmse.to_bits(), m2.vis_rmse.to_bits());
        assert_eq!(m1.oklab_de95.to_bits(), m2.oklab_de95.to_bits());
        assert_eq!(m1.segment_count, m2.segment_count);
        assert_eq!(m1.svg_bytes, m2.svg_bytes);
        assert_eq!(m1.self_intersections, m2.self_intersections);
    }
}

#[test]
fn pareto_gate_rejects_over_two_percent_oklab_regression() {
    let mut base_cats = BTreeMap::new();
    base_cats.insert(
        "precision_geometry".to_string(),
        CategorySummary {
            cases: 6,
            vis_rmse: 4.0,
            oklab_de95: 0.100,
            segments: 120,
            svg_kb: 4.0,
            self_intersections: 0,
            latency_ms: 10.0,
            peak_rss_mib: 20.0,
            pareto_5d: None,
        },
    );
    let baseline = EvalReport {
        schema_version: 1,
        quick: false,
        categories: base_cats,
    };

    let mut pass_report = baseline.clone();
    pass_report
        .categories
        .get_mut("precision_geometry")
        .expect("cat")
        .oklab_de95 = 0.1019; // +1.9% <= 2.0%
    assert!(compare_reports(&baseline, &pass_report));

    let mut fail_report = baseline.clone();
    fail_report
        .categories
        .get_mut("precision_geometry")
        .expect("cat")
        .oklab_de95 = 0.1025; // +2.5% > 2.0%
    assert!(!compare_reports(&baseline, &fail_report));
}

#[test]
fn vectorgraph_pipeline_circle_with_hole_parity() {
    let (w, h) = (64usize, 64usize);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 + 0.5 - 32.0;
            let dy = y as f64 + 0.5 - 32.0;
            let r = (dx * dx + dy * dy).sqrt();
            let idx = (y * w + x) * 4;
            if (10.0..=24.0).contains(&r) {
                rgba[idx..idx + 4].copy_from_slice(&[30, 120, 220, 255]);
            } else {
                rgba[idx..idx + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }
    }
    let opts = kurva_color::QuantizeOptions {
        max_colors: 4,
        auto_colors: true,
    };
    let qres = kurva_color::quantize_rgba(&rgba, w, h, opts).expect("quantize");
    let graph = kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
        .expect("extract");
    let simplified = kurva_poly::simplify_graph(&graph, 0.5, 60.0).expect("simplify");
    let (fitted, _) =
        kurva_fit::fit_and_optimize_graph(&simplified, &qres.raster, Some(&qres.rgba_bytes), 0.35)
            .expect("fit");
    let svg = kurva_svg::render_svg_graph(&fitted).expect("svg");
    assert!(svg.contains("<svg"));
    let seg_count: usize = fitted.chains.iter().map(|c| c.segments.len()).sum();
    assert!(seg_count <= 20, "expected <= 20 segments, got {seg_count}");
    let rendered = crate::rasterizer::rasterize_graph(&fitted, w, h, true).expect("rast");
    let ref_img = crate::RgbaImage::from_raw(w, h, rgba).expect("ref");
    let m = crate::metrics::compute_metrics(
        &ref_img,
        &rendered,
        &fitted.to_vector_paths(),
        svg.len(),
        1.0,
    );
    let contours =
        kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes).expect("v1_c");
    let polys = kurva_poly::simplify_contours(&contours, 0.5, 60.0).expect("v1_p");
    let v1_paths = kurva_fit::fit_polylines(&polys, 0.35).expect("v1_f");
    let v1_rast =
        crate::rasterizer::rasterize_paths(&v1_paths, &qres.raster.palette, w, h, [0, 0, 0, 0])
            .expect("v1_r");
    let v1_m = crate::metrics::compute_metrics(&ref_img, &v1_rast, &v1_paths, svg.len(), 1.0);
    assert!(
        m.vis_rmse <= v1_m.vis_rmse + 1.5,
        "v2 vis_rmse {} exceeded v1 {} + 1.5",
        m.vis_rmse,
        v1_m.vis_rmse
    );
}
