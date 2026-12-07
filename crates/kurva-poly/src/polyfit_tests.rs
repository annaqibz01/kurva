use kurva_types::{
    ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, Point2D, VectorGraph,
};

use crate::polyfit_corner::{classify_vertex, CornerClass};
use crate::polyfit_dp::polyfit_simplify_chain;
use crate::regularity::{apply_global_regularity, MAX_REGULARITY_SHIFT};
use crate::simplify_graph;

#[test]
fn polyfit_reversal_equivariance() {
    let raw = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(2.0, 0.05),
        Point2D::new(4.0, 0.02),
        Point2D::new(5.0, 1.5),
        Point2D::new(5.02, 3.5),
        Point2D::new(5.0, 5.0),
    ];
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: raw[0],
            valence: 2,
            ..Default::default()
        },
        GraphNode {
            id: 1,
            pos: raw[5],
            valence: 2,
            ..Default::default()
        },
    ];
    let chain = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 1,
        samples: raw.clone(),
        ..Default::default()
    };
    let fwd = polyfit_simplify_chain(&raw, 0.25, 0.01, &nodes, &chain, 60.0);

    let rev_raw: Vec<Point2D<f64>> = raw.iter().copied().rev().collect();
    let rev_chain = GraphChain {
        id: 0,
        start_node: 1,
        end_node: 0,
        samples: rev_raw.clone(),
        ..Default::default()
    };
    let rev = polyfit_simplify_chain(&rev_raw, 0.25, 0.01, &nodes, &rev_chain, 60.0);

    let fwd_rev: Vec<Point2D<f64>> = fwd.samples.iter().copied().rev().collect();
    assert_eq!(fwd_rev, rev.samples);
    assert_eq!(fwd.is_corner_start, rev.is_corner_end);
    assert_eq!(fwd.is_corner_end, rev.is_corner_start);
}

#[test]
fn three_way_corner_classifier_separates_cusp_from_smooth_bend() {
    // Sharp 90-degree Line-Line corner.
    let sharp = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(5.0, 0.0),
        Point2D::new(10.0, 0.0),
        Point2D::new(10.0, 5.0),
        Point2D::new(10.0, 10.0),
    ];
    let c_sharp = classify_vertex(&sharp, 0, 2, 4, 45.0);
    assert_ne!(c_sharp, CornerClass::SingleCurve);

    // Gentle parabolic arc (SingleCurve).
    let smooth: Vec<Point2D<f64>> = (0..=4)
        .map(|i| {
            let t = i as f64 / 4.0;
            let x = t * 10.0;
            let y = 2.0 * (1.0 - (2.0 * t - 1.0).powi(2));
            Point2D::new(x, y)
        })
        .collect();
    let c_smooth = classify_vertex(&smooth, 0, 2, 4, 45.0);
    assert_eq!(c_smooth, CornerClass::SingleCurve);
}

#[test]
fn regularity_enforces_hard_shift_cap_watertightness_and_determinism() {
    let c0 = ColorRgb::new(10, 20, 30);
    let c1 = ColorRgb::new(200, 100, 50);
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: Point2D::new(0.0, 0.0),
            valence: 3,
            pinned: false,
            ..Default::default()
        },
        GraphNode {
            id: 1,
            pos: Point2D::new(10.0, 0.2),
            valence: 3,
            pinned: false,
            ..Default::default()
        },
        GraphNode {
            id: 2,
            pos: Point2D::new(10.1, 10.0),
            valence: 3,
            pinned: false,
            ..Default::default()
        },
    ];
    let chains = vec![
        GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(5.0, 0.1),
                Point2D::new(10.0, 0.2),
            ],
            left_region: Some(0),
            ..Default::default()
        },
        GraphChain {
            id: 1,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(10.0, 0.2),
                Point2D::new(10.05, 5.0),
                Point2D::new(10.1, 10.0),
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
                Point2D::new(10.1, 10.0),
                Point2D::new(0.0, 10.0),
                Point2D::new(0.0, 0.0),
            ],
            left_region: Some(0),
            ..Default::default()
        },
        GraphChain {
            id: 3,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(10.0, 0.2),
                Point2D::new(20.0, 0.2),
                Point2D::new(20.0, 10.0),
                Point2D::new(10.1, 10.0),
            ],
            left_region: Some(1),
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
            signed_area: 100.0,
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
            signed_area: 100.0,
            ..Default::default()
        },
    ];
    let graph = VectorGraph {
        width: 24,
        height: 12,
        palette: vec![c0, c1],
        nodes,
        chains,
        regions,
        ..VectorGraph::default()
    };

    let run1 = simplify_graph(&graph, 0.5, 60.0).expect("run1");
    let run2 = simplify_graph(&graph, 0.5, 60.0).expect("run2");
    assert_eq!(run1, run2);
    assert!(run1.validate_watertightness().is_ok());

    let mut reg = graph.clone();
    apply_global_regularity(&mut reg);
    for (before, after) in graph.nodes.iter().zip(reg.nodes.iter()) {
        assert!(after.pos.x.is_finite() && after.pos.y.is_finite());
        let shift = (after.pos.x - before.pos.x).hypot(after.pos.y - before.pos.y);
        assert!(
            shift <= MAX_REGULARITY_SHIFT + 1.0e-9,
            "node shift {shift} > 0.35"
        );
    }
    for (c_before, c_after) in graph.chains.iter().zip(reg.chains.iter()) {
        for (pb, pa) in c_before.samples.iter().zip(c_after.samples.iter()) {
            assert!(pa.x.is_finite() && pa.y.is_finite());
            let shift = (pa.x - pb.x).hypot(pa.y - pb.y);
            assert!(
                shift <= MAX_REGULARITY_SHIFT + 1.0e-9,
                "sample shift {shift} > 0.35"
            );
        }
    }
}

#[test]
fn micro_corner_chamfer_locks_sharp_line_line_corners() {
    use crate::micro_corner::detect_locked_micro_corners;
    use crate::polyfit_corner::CornerClass;
    use crate::polyfit_dp::polyfit_simplify_chain_with_contrast;

    // 2.5 px chamfer flanked by ~45 deg turns (below 60 deg threshold, above 35 deg).
    let raw = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(8.0, 0.0),
        Point2D::new(10.0, 1.8),
        Point2D::new(10.0, 10.0),
    ];
    let locked = detect_locked_micro_corners(&raw, 0.85);
    assert_eq!(locked, vec![1, 2]);
    assert!(detect_locked_micro_corners(&raw, 0.20).is_empty());

    let nodes = vec![
        GraphNode {
            id: 0,
            pos: raw[0],
            valence: 2,
            ..Default::default()
        },
        GraphNode {
            id: 1,
            pos: raw[3],
            valence: 2,
            ..Default::default()
        },
    ];
    let chain = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 1,
        samples: raw.clone(),
        ..Default::default()
    };
    let fwd = polyfit_simplify_chain_with_contrast(&raw, 0.5, 0.01, &nodes, &chain, 60.0, 0.85);
    assert_eq!(
        fwd.samples.len(),
        4,
        "chamfer vertices must not be collapsed"
    );
    assert_eq!(
        fwd.corner_classes,
        vec![CornerClass::LineLine, CornerClass::LineLine]
    );

    let rev_raw: Vec<Point2D<f64>> = raw.iter().copied().rev().collect();
    let rev_chain = GraphChain {
        id: 0,
        start_node: 1,
        end_node: 0,
        samples: rev_raw.clone(),
        ..Default::default()
    };
    let rev =
        polyfit_simplify_chain_with_contrast(&rev_raw, 0.5, 0.01, &nodes, &rev_chain, 60.0, 0.85);
    let rev_back: Vec<Point2D<f64>> = rev.samples.into_iter().rev().collect();
    assert_eq!(fwd.samples, rev_back);
}
