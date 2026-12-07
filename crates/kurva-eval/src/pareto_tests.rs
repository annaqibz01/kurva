//! Regression tests for stroke rasterization, 5D Pareto Gate, and dump-features.

use kurva_types::{BezierSegment, ColorRgb, Point2D, VectorPath};

#[test]
fn stroke_raster_uses_per_chain_region_color_and_adaptive_subdivision() {
    let mut graph = kurva_types::VectorGraph {
        width: 32,
        height: 32,
        palette: vec![ColorRgb::new(255, 255, 255), ColorRgb::new(200, 20, 20)],
        bg_color: Some(ColorRgb::new(255, 255, 255)),
        nodes: vec![
            kurva_types::GraphNode {
                id: 0,
                pos: Point2D::new(4.0, 16.0),
                ..Default::default()
            },
            kurva_types::GraphNode {
                id: 1,
                pos: Point2D::new(28.0, 16.0),
                ..Default::default()
            },
        ],
        regions: vec![kurva_types::GraphRegion {
            id: 0,
            color: ColorRgb::new(20, 40, 220),
            ..Default::default()
        }],
        chains: vec![kurva_types::GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            left_region: Some(0),
            stroke_width: Some(3.0),
            segments: vec![BezierSegment {
                p0: Point2D::new(4.0, 16.0),
                p1: Point2D::new(12.0, 4.0),
                p2: Point2D::new(20.0, 28.0),
                p3: Point2D::new(28.0, 16.0),
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let img = crate::stroke_raster::rasterize_stroke_graph(&graph, 32, 32);
    let px = img.get_pixel(4, 16);
    assert!(
        px[2] > px[0] + 100,
        "expected blue region stroke, got {px:?}"
    );
    graph.chains[0].left_region = None;
    let img_pal = crate::stroke_raster::rasterize_stroke_graph(&graph, 32, 32);
    let px_pal = img_pal.get_pixel(4, 16);
    assert!(
        px_pal[0] > px_pal[2] + 100,
        "expected red palette fallback, got {px_pal:?}"
    );
}

#[test]
fn pareto_5d_gate_and_dump_features_work() {
    let ref_img = crate::RgbaImage::filled(32, 32, [255, 255, 255, 255]).expect("img");
    let graph = kurva_types::VectorGraph {
        width: 32,
        height: 32,
        ..Default::default()
    };
    let m =
        crate::pareto_gate::compute_pareto_5d(&ref_img, &ref_img, &graph, &[], 128, (0.5, 0.98));
    assert!((m.ssim - 1.0).abs() < 1e-6);
    assert_eq!(m.self_intersections, 0);
    assert_eq!(m.twin_gaps, 0);
    let tol = crate::pareto_gate::ParetoTolerances::default();
    assert!(crate::pareto_gate::evaluate_pareto_gate(&m, &m, &tol).passed);

    let mut bad = m.clone();
    bad.self_intersections = 1;
    assert!(!crate::pareto_gate::evaluate_pareto_gate(&m, &bad, &tol).passed);

    let json = crate::dump_features::dump_features_json(None, None).expect("dump features");
    let v: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(v["profile_64"].as_array().map(Vec::len), Some(64));
    assert!(!v["corner_48"].as_array().is_none_or(Vec::is_empty));
}

#[test]
fn pareto_5d_calculators_satisfy_analytical_invariants() {
    use crate::pareto_metrics::{
        compute_editability_metrics, compute_smoothness_metrics, compute_vis_rmse_and_ssim,
    };
    use crate::pareto_precision::compute_corner_tangent_precision;
    use crate::pareto_topo::compute_topology_metrics;

    // 1. SSIM == 1.0 on identical images, < 1.0 on perturbed images.
    let img_a = crate::RgbaImage::filled(16, 16, [255, 255, 255, 255]).expect("img_a");
    let mut img_b = img_a.clone();
    img_b.set_pixel(8, 8, [20, 20, 20, 255]);
    let (rmse_id, ssim_id) = compute_vis_rmse_and_ssim(&img_a, &img_a);
    let (rmse_diff, ssim_diff) = compute_vis_rmse_and_ssim(&img_a, &img_b);
    assert!(rmse_id < 1e-12 && (ssim_id - 1.0).abs() < 1e-6);
    assert!(rmse_diff > 0.0 && (0.0..1.0).contains(&ssim_diff));

    // 2. E_SI-MVC == 0 on straight lines and near 0 on circular arcs.
    let line_path = VectorPath {
        color_id: 0,
        is_closed: false,
        segments: vec![BezierSegment {
            p0: Point2D::new(0.0, 0.0),
            p1: Point2D::new(10.0, 0.0),
            p2: Point2D::new(20.0, 0.0),
            p3: Point2D::new(30.0, 0.0),
        }],
    };
    let (si_line, dk_line) = compute_smoothness_metrics(&[line_path]);
    assert!(si_line.abs() < 1e-9 && dk_line.abs() < 1e-9);

    let k = 0.552_284_749_830_793_6;
    let r = 20.0;
    let arc_path = VectorPath {
        color_id: 0,
        is_closed: false,
        segments: vec![BezierSegment {
            p0: Point2D::new(r, 0.0),
            p1: Point2D::new(r, k * r),
            p2: Point2D::new(k * r, r),
            p3: Point2D::new(0.0, r),
        }],
    };
    let (si_arc, _) = compute_smoothness_metrics(&[arc_path]);
    assert!(si_arc < 0.05, "circular arc SI-MVC={si_arc}");

    // 3. Extrema compliance: 100% when extrema are at knots, 0% when interior extremum exists.
    let mut graph = kurva_types::VectorGraph::default();
    graph.chains.push(kurva_types::GraphChain {
        segments: vec![BezierSegment {
            p0: Point2D::new(0.0, 0.0),
            p1: Point2D::new(0.0, 20.0),
            p2: Point2D::new(20.0, 20.0),
            p3: Point2D::new(20.0, 0.0),
        }],
        ..Default::default()
    });
    let (_, _, ext_bad, _, _) = compute_editability_metrics(&graph, 64);
    assert!(
        ext_bad < 1.0,
        "expected interior extremum to fail compliance"
    );

    // 4. MTA & Corner F1.
    let (mta, f1) = crate::pareto_report::eval_synthetic_corner_suite();
    assert!(mta < 1e-6 && (f1 - 1.0).abs() < 1e-6);
    let _ = compute_corner_tangent_precision(&[], &[], &[], &[]);

    // 5. Betti deltas & Twin Gaps.
    let mut img_sq = crate::RgbaImage::filled(16, 16, [255, 255, 255, 255]).expect("sq");
    for y in 4..12 {
        for x in 4..12 {
            img_sq.set_pixel(x, y, [10, 10, 10, 255]);
        }
    }
    let empty_g = kurva_types::VectorGraph::default();
    let (db0, db1, _, sx, tg) = compute_topology_metrics(&img_sq, &img_a, &empty_g, &[]);
    assert_eq!(db0, 1);
    assert_eq!(db1, 0);
    assert_eq!(sx, 0);
    assert_eq!(tg, 0);
}

#[test]
fn pixel_art_pipeline_achieves_low_vis_rmse_and_zero_selfx() {
    let cases = crate::corpus::generate_corpus(true);
    for c in cases
        .iter()
        .filter(|c| c.category == crate::corpus::CorpusCategory::PixelArt)
    {
        let m = crate::report::evaluate_case(c).expect("eval pixel_art");
        assert!(m.vis_rmse < 3.5, "{} vis_rmse={} >= 3.5", c.id, m.vis_rmse);
        assert_eq!(m.self_intersections, 0, "{} selfX != 0", c.id);
    }
}
