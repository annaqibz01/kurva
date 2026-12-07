//! Regression tests for stroke rasterization, 5D Pareto Gate, and dump-features.

use kurva_types::{BezierSegment, ColorRgb, Point2D};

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
    assert!(!v["corner_36"].as_array().is_none_or(Vec::is_empty));
}
