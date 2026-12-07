use kurva_types::{ColorRgb, GraphChain, GraphNode, GraphRegion, Point2D, VectorGraph};

use crate::contrast_fairing::should_run_greens_opt;
use crate::fit_graph;

#[test]
fn contrast_gate_and_1536x2048_monochrome_emblem_vectorize_rapidly() {
    assert!(!should_run_greens_opt(0.15));
    assert!(!should_run_greens_opt(0.35));
    assert!(should_run_greens_opt(0.50));

    let mut nodes = Vec::new();
    let mut chains = Vec::new();
    for pair_idx in 0..40 {
        let y0 = 80.0 + pair_idx as f64 * 45.0;
        let y1 = y0 + 35.0;
        let base_n = nodes.len();
        nodes.push(GraphNode {
            id: base_n,
            pos: Point2D::new(200.0, y0),
            valence: 1,
            ..Default::default()
        });
        nodes.push(GraphNode {
            id: base_n + 1,
            pos: Point2D::new(200.0, y1),
            valence: 1,
            ..Default::default()
        });
        nodes.push(GraphNode {
            id: base_n + 2,
            pos: Point2D::new(1336.0, y0),
            valence: 1,
            ..Default::default()
        });
        nodes.push(GraphNode {
            id: base_n + 3,
            pos: Point2D::new(1336.0, y1),
            valence: 1,
            ..Default::default()
        });

        chains.push(GraphChain {
            id: chains.len(),
            start_node: base_n,
            end_node: base_n + 1,
            samples: vec![
                Point2D::new(200.0, y0),
                Point2D::new(195.0, 0.5 * (y0 + y1)),
                Point2D::new(200.0, y1),
            ],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        });
        chains.push(GraphChain {
            id: chains.len(),
            start_node: base_n + 2,
            end_node: base_n + 3,
            samples: vec![
                Point2D::new(1336.0, y0),
                Point2D::new(1341.0, 0.5 * (y0 + y1)),
                Point2D::new(1336.0, y1),
            ],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        });
    }

    let graph = VectorGraph {
        width: 1536,
        height: 2048,
        nodes,
        chains,
        regions: vec![
            GraphRegion {
                id: 0,
                color: ColorRgb::new(20, 20, 20),
                ..Default::default()
            },
            GraphRegion {
                id: 1,
                color: ColorRgb::new(240, 240, 240),
                ..Default::default()
            },
        ],
        ..VectorGraph::default()
    };

    let t0 = std::time::Instant::now();
    let fitted = fit_graph(&graph, 0.5).expect("fit_graph 1536x2048");
    assert!(t0.elapsed().as_secs_f64() < 2.0, "expected fast < 2s fit");
    for c in &fitted.chains {
        assert!(!c.segments.is_empty());
        assert_eq!(c.segments[0].p0, fitted.nodes[c.start_node].pos);
        assert_eq!(c.segments.last().unwrap().p3, fitted.nodes[c.end_node].pos);
        for s in &c.segments {
            assert!(s.p0.x.is_finite() && s.p0.y.is_finite());
            assert!(s.p3.x.is_finite() && s.p3.y.is_finite());
        }
    }
}

#[test]
fn control_polygon_guard_rejects_folded_and_self_intersecting_shifts() {
    use crate::parallel_stroke_geom::is_valid_shifted_segment;
    use kurva_types::BezierSegment;

    let valid = BezierSegment {
        p0: Point2D::new(0.0, 0.0),
        p1: Point2D::new(4.0, 2.0),
        p2: Point2D::new(8.0, 2.0),
        p3: Point2D::new(12.0, 0.0),
    };
    assert!(is_valid_shifted_segment(&valid));

    // Self-intersecting control-polygon legs (p0, p1) and (p2, p3).
    let crossed = BezierSegment {
        p0: Point2D::new(0.0, 0.0),
        p1: Point2D::new(10.0, 5.0),
        p2: Point2D::new(2.0, 5.0),
        p3: Point2D::new(12.0, 0.0),
    };
    assert!(!is_valid_shifted_segment(&crossed));

    // Non-monotone backward-folded handle.
    let folded = BezierSegment {
        p0: Point2D::new(0.0, 0.0),
        p1: Point2D::new(-3.0, 2.0),
        p2: Point2D::new(8.0, 2.0),
        p3: Point2D::new(12.0, 0.0),
    };
    assert!(!is_valid_shifted_segment(&folded));
}
