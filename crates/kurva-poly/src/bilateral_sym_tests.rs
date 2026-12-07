use kurva_types::{GraphChain, GraphNode, Point2D, VectorGraph};

use crate::bilateral_sym::apply_selective_bilateral_symmetry;

#[test]
fn selective_bilateral_symmetry_mirrors_borders_leaves_center_untouched() {
    let mut graph = VectorGraph {
        width: 100,
        height: 100,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(20.0, 20.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(20.0, 80.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 2,
                pos: Point2D::new(80.4, 20.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 3,
                pos: Point2D::new(80.4, 80.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 4,
                pos: Point2D::new(42.0, 40.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 5,
                pos: Point2D::new(63.0, 55.0),
                valence: 1,
                ..Default::default()
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 1,
                samples: vec![
                    Point2D::new(20.0, 20.0),
                    Point2D::new(15.0, 50.0),
                    Point2D::new(20.0, 80.0),
                ],
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 2,
                end_node: 3,
                samples: vec![
                    Point2D::new(80.4, 20.0),
                    Point2D::new(85.6, 50.0),
                    Point2D::new(80.4, 80.0),
                ],
                ..Default::default()
            },
            GraphChain {
                id: 2,
                start_node: 4,
                end_node: 5,
                samples: vec![
                    Point2D::new(42.0, 40.0),
                    Point2D::new(51.0, 44.0),
                    Point2D::new(63.0, 55.0),
                ],
                ..Default::default()
            },
        ],
        ..VectorGraph::default()
    };
    let orig_center = graph.chains[2].samples.clone();
    apply_selective_bilateral_symmetry(&mut graph);
    assert!(graph.validate_watertightness().is_ok());
    assert_eq!(
        graph.chains[2].samples, orig_center,
        "asymmetric center must be untouched"
    );
    for (l, r) in graph.chains[0]
        .samples
        .iter()
        .zip(graph.chains[1].samples.iter())
    {
        assert!(((l.x + r.x) - 100.0).abs() < 2.0, "expected mirrored x");
        assert!((l.y - r.y).abs() < 1.0e-6);
    }
}

#[test]
fn hard_corner_subchain_splitting_preserves_junctions_and_runs_linear() {
    use crate::micro_corner::split_bounded_anchors;
    use crate::simplify_graph;

    let mut samples = Vec::with_capacity(500);
    for i in 0..500 {
        let t = i as f64 / 499.0;
        let x = 10.0 + t * 200.0;
        let y = 50.0 + (t * std::f64::consts::PI).sin() * 15.0;
        samples.push(Point2D::new(x, y));
    }
    let mut anchors = vec![0usize, 499];
    split_bounded_anchors(&samples, &mut anchors, 120);
    assert!(anchors.windows(2).all(|w| w[1] - w[0] <= 120));

    let graph = VectorGraph {
        width: 240,
        height: 120,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: samples[0],
                valence: 3,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: samples[499],
                valence: 3,
                ..Default::default()
            },
        ],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: samples.clone(),
            ..Default::default()
        }],
        ..VectorGraph::default()
    };
    let simplified = simplify_graph(&graph, 0.5, 60.0).expect("simplify");
    assert!(simplified.validate_watertightness().is_ok());
    assert_eq!(simplified.chains[0].samples[0], samples[0]);
    assert_eq!(*simplified.chains[0].samples.last().unwrap(), samples[499]);
}

#[test]
fn small_typography_micro_segments_bypass_bilateral_symmetry() {
    let left_pts: Vec<Point2D<f64>> = (0..10)
        .map(|i| Point2D::new(20.0 + (i % 2) as f64 * 0.4, 20.0 + i as f64 * 1.0))
        .collect();
    let right_pts: Vec<Point2D<f64>> = (0..10)
        .map(|i| Point2D::new(80.6 - (i % 2) as f64 * 0.4, 20.0 + i as f64 * 1.0))
        .collect();
    let mut graph = VectorGraph {
        width: 100,
        height: 100,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: left_pts[0],
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: left_pts[9],
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 2,
                pos: right_pts[0],
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 3,
                pos: right_pts[9],
                valence: 1,
                ..Default::default()
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 1,
                samples: left_pts.clone(),
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 2,
                end_node: 3,
                samples: right_pts.clone(),
                ..Default::default()
            },
        ],
        ..VectorGraph::default()
    };
    apply_selective_bilateral_symmetry(&mut graph);
    assert_eq!(graph.chains[0].samples, left_pts);
    assert_eq!(graph.chains[1].samples, right_pts);
}
