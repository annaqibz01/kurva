use super::*;
use kurva_types::{ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion};

#[test]
fn simplify_graph_preserves_t_junction_watertightness() {
    let c0 = ColorRgb::new(255, 0, 0);
    let c1 = ColorRgb::new(0, 255, 0);
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: Point2D::new(0.0, 0.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
        GraphNode {
            id: 1,
            pos: Point2D::new(5.0, 0.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
        GraphNode {
            id: 2,
            pos: Point2D::new(5.0, 10.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
    ];
    let chains = vec![
        GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(2.5, 0.05),
                Point2D::new(5.0, 0.0),
            ],
            left_region: Some(0),
            right_region: None,
            ..Default::default()
        },
        GraphChain {
            id: 1,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(5.0, 0.0),
                Point2D::new(5.04, 5.0),
                Point2D::new(5.0, 10.0),
            ],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        },
        GraphChain {
            id: 2,
            start_node: 2,
            end_node: 0,
            samples: vec![
                Point2D::new(5.0, 10.0),
                Point2D::new(0.0, 10.0),
                Point2D::new(0.0, 0.0),
            ],
            left_region: Some(0),
            right_region: None,
            ..Default::default()
        },
        GraphChain {
            id: 3,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(5.0, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(5.0, 10.0),
            ],
            left_region: Some(1),
            right_region: None,
            ..Default::default()
        },
    ];
    let regions = vec![
        GraphRegion {
            id: 0,
            color: c0,
            fill: FillStyle::Solid(c0),
            outer: vec![
                DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 1,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 2,
                    reversed: false,
                },
            ],
            signed_area: 25.0,
            ..Default::default()
        },
        GraphRegion {
            id: 1,
            color: c1,
            fill: FillStyle::Solid(c1),
            outer: vec![
                DirectedChainRef {
                    chain_id: 3,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 1,
                    reversed: true,
                },
            ],
            signed_area: 25.0,
            ..Default::default()
        },
    ];
    let graph = VectorGraph {
        width: 10,
        height: 10,
        palette: vec![c0, c1],
        nodes,
        chains,
        regions,
        ..VectorGraph::default()
    };
    let simplified = simplify_graph(&graph, 0.5, 135.0).expect("simplify");
    assert!(simplified.validate_watertightness().is_ok());
    assert_eq!(simplified.chains[1].samples.len(), 2);
}

#[test]
fn simplify_graph_rejects_non_finite_inputs() {
    let mut graph = VectorGraph::default();
    graph.nodes.push(GraphNode {
        id: 0,
        pos: Point2D::new(f64::NAN, 0.0),
        ..Default::default()
    });
    assert!(simplify_graph(&graph, 0.5, 135.0).is_err());
    assert!(simplify_graph(&VectorGraph::default(), -1.0, 135.0).is_err());
}

#[test]
fn stair_stepped_square_simplifies_to_at_most_8_segments() {
    let c0 = ColorRgb::new(10, 10, 10);
    let mut samples = Vec::new();
    for i in 0..=40 {
        let jitter = if i % 2 == 0 { 0.1 } else { -0.1 };
        samples.push(Point2D::new(i as f64 * 5.0, jitter));
    }
    for i in 1..=40 {
        samples.push(Point2D::new(200.0, i as f64 * 5.0));
    }
    for i in 1..=40 {
        samples.push(Point2D::new(200.0 - i as f64 * 5.0, 200.0));
    }
    for i in 1..=40 {
        samples.push(Point2D::new(0.0, 200.0 - i as f64 * 5.0));
    }
    let graph = VectorGraph {
        width: 220,
        height: 220,
        palette: vec![c0],
        nodes: vec![GraphNode {
            id: 0,
            pos: samples[0],
            valence: 2,
            ..Default::default()
        }],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 0,
            samples,
            left_region: Some(0),
            ..Default::default()
        }],
        regions: vec![GraphRegion {
            id: 0,
            color: c0,
            fill: FillStyle::Solid(c0),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            signed_area: 40000.0,
            ..Default::default()
        }],
        ..VectorGraph::default()
    };
    let simplified = simplify_graph(&graph, 0.5, 60.0).expect("simplify");
    let seg_count = simplified.chains[0].samples.len().saturating_sub(1);
    assert!(seg_count <= 8, "expected <= 8 segments, got {seg_count}");
}
