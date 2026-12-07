use kurva_types::{BezierSegment, GraphChain, GraphNode, Point2D, VectorGraph};

use crate::parallel_stroke::fair_parallel_strokes;
use crate::symmetry_snap::snap_bilateral_symmetry;

fn thickness_variance(a: &[BezierSegment], b: &[BezierSegment]) -> f64 {
    let dists: Vec<f64> = (0..12)
        .map(|k| {
            let t = (k as f64 + 0.5) / 12.0;
            let pa = a[0].sample(t);
            let pb = b[0].sample(t);
            pa.distance(pb)
        })
        .collect();
    let mean = dists.iter().sum::<f64>() / dists.len() as f64;
    dists.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / dists.len() as f64
}

#[test]
fn parallel_wall_fairing_reduces_thickness_variance_and_preserves_endpoints() {
    let inner = vec![
        BezierSegment {
            p0: Point2D::new(10.0, 10.0),
            p1: Point2D::new(10.0, 20.0),
            p2: Point2D::new(10.0, 30.0),
            p3: Point2D::new(10.0, 40.0),
        },
        BezierSegment {
            p0: Point2D::new(10.0, 40.0),
            p1: Point2D::new(10.0, 50.0),
            p2: Point2D::new(10.0, 60.0),
            p3: Point2D::new(10.0, 70.0),
        },
    ];
    let outer = vec![
        BezierSegment {
            p0: Point2D::new(14.0, 70.0),
            p1: Point2D::new(13.4, 60.0),
            p2: Point2D::new(14.6, 50.0),
            p3: Point2D::new(14.0, 40.0),
        },
        BezierSegment {
            p0: Point2D::new(14.0, 40.0),
            p1: Point2D::new(13.3, 30.0),
            p2: Point2D::new(14.7, 20.0),
            p3: Point2D::new(14.0, 10.0),
        },
    ];
    let outer_rev_for_var = vec![BezierSegment {
        p0: outer[1].p3,
        p1: outer[1].p2,
        p2: outer[1].p1,
        p3: outer[1].p0,
    }];
    let var_before = thickness_variance(&inner, &outer_rev_for_var);

    let mut graph = VectorGraph {
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(10.0, 10.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(10.0, 70.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 2,
                pos: Point2D::new(14.0, 70.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 3,
                pos: Point2D::new(14.0, 10.0),
                valence: 1,
                ..Default::default()
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 1,
                segments: inner,
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 2,
                end_node: 3,
                segments: outer,
                ..Default::default()
            },
        ],
        ..VectorGraph::default()
    };

    fair_parallel_strokes(&mut graph);
    let after_outer = vec![BezierSegment {
        p0: graph.chains[1].segments[1].p3,
        p1: graph.chains[1].segments[1].p2,
        p2: graph.chains[1].segments[1].p1,
        p3: graph.chains[1].segments[1].p0,
    }];
    let var_after = thickness_variance(&graph.chains[0].segments, &after_outer);
    assert!(
        var_after < var_before,
        "expected variance {var_after} < {var_before}"
    );
    assert_eq!(graph.chains[0].segments[0].p0, Point2D::new(10.0, 10.0));
    assert_eq!(graph.chains[1].segments[1].p3, Point2D::new(14.0, 10.0));
}

#[test]
fn selective_bilateral_symmetry_snaps_beziers_and_is_finite() {
    let seg_l = BezierSegment {
        p0: Point2D::new(20.0, 20.0),
        p1: Point2D::new(15.0, 35.0),
        p2: Point2D::new(15.0, 65.0),
        p3: Point2D::new(20.0, 80.0),
    };
    let seg_r = BezierSegment {
        p0: Point2D::new(80.6, 20.0),
        p1: Point2D::new(85.4, 35.0),
        p2: Point2D::new(85.4, 65.0),
        p3: Point2D::new(80.6, 80.0),
    };
    let seg_center = BezierSegment {
        p0: Point2D::new(40.0, 45.0),
        p1: Point2D::new(45.0, 42.0),
        p2: Point2D::new(58.0, 50.0),
        p3: Point2D::new(66.0, 60.0),
    };
    let mut graph = VectorGraph {
        width: 100,
        height: 100,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: seg_l.p0,
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: seg_l.p3,
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 2,
                pos: seg_r.p0,
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 3,
                pos: seg_r.p3,
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 4,
                pos: seg_center.p0,
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 5,
                pos: seg_center.p3,
                valence: 1,
                ..Default::default()
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 1,
                segments: vec![seg_l],
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 2,
                end_node: 3,
                segments: vec![seg_r],
                ..Default::default()
            },
            GraphChain {
                id: 2,
                start_node: 4,
                end_node: 5,
                segments: vec![seg_center],
                ..Default::default()
            },
        ],
        ..VectorGraph::default()
    };

    snap_bilateral_symmetry(&mut graph, None);
    assert_eq!(
        graph.chains[2].segments[0], seg_center,
        "asymmetric center must be untouched"
    );
    let l = graph.chains[0].segments[0];
    let r = graph.chains[1].segments[0];
    assert!(l.p0.x.is_finite() && r.p0.x.is_finite());
    assert!((l.p0.y - r.p0.y).abs() < 1.0e-6);

    // Degenerate empty graph is safe.
    let mut empty = VectorGraph::default();
    fair_parallel_strokes(&mut empty);
    snap_bilateral_symmetry(&mut empty, None);
}
