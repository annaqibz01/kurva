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
