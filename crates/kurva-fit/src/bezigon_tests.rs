use kurva_types::{
    BezierSegment, ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion,
    IndexedRaster, Point2D, VectorGraph,
};

use crate::bezigon_energy::prior_energy_pair;
use crate::bezigon_opt::fit_and_optimize_graph;
use crate::green_clip::accumulate_segment_window;

#[test]
fn green_coverage_exact_interior_exterior_diagonal_and_partition_of_unity() {
    // Unit square [2, 3] x [2, 3] traversed CW: (2,2)->(3,2)->(3,3)->(2,3)->(2,2)
    let mut cov = vec![0.0_f64; 25];
    let edges = [
        (Point2D::new(2.0, 2.0), Point2D::new(3.0, 2.0)),
        (Point2D::new(3.0, 2.0), Point2D::new(3.0, 3.0)),
        (Point2D::new(3.0, 3.0), Point2D::new(2.0, 3.0)),
        (Point2D::new(2.0, 3.0), Point2D::new(2.0, 2.0)),
    ];
    for (a, b) in edges {
        accumulate_segment_window(a, b, 0, 0, 5, 5, &mut cov);
    }
    // Cell (2,2) has |cov| == 1.0, exterior cells have 0.0.
    assert!((cov[2 * 5 + 2].abs() - 1.0).abs() < 1.0e-12);
    assert!(cov[0].abs() < 1.0e-12);
    assert!(cov[4 * 5 + 4].abs() < 1.0e-12);

    // Diagonal split on cell (1,1): triangle (1,1)->(2,1)->(1,2)->(1,1)
    let mut tri = vec![0.0_f64; 9];
    let tri_edges = [
        (Point2D::new(1.0, 1.0), Point2D::new(2.0, 1.0)),
        (Point2D::new(2.0, 1.0), Point2D::new(1.0, 2.0)),
        (Point2D::new(1.0, 2.0), Point2D::new(1.0, 1.0)),
    ];
    for (a, b) in tri_edges {
        accumulate_segment_window(a, b, 0, 0, 3, 3, &mut tri);
    }
    assert!((tri[4].abs() - 0.5).abs() < 1.0e-12);

    // Partition of unity: forward vs reversed shared edge sums to exact zero everywhere.
    let mut fwd = vec![0.0_f64; 16];
    let mut rev = vec![0.0_f64; 16];
    let (p, q) = (Point2D::new(1.2, 0.3), Point2D::new(2.8, 3.7));
    accumulate_segment_window(p, q, 0, 0, 4, 4, &mut fwd);
    accumulate_segment_window(q, p, 0, 0, 4, 4, &mut rev);
    for (a, b) in fwd.iter().zip(rev.iter()) {
        assert!((a + b).abs() < 1.0e-12);
    }
}

#[test]
fn optimizer_converges_without_self_intersection_and_reports_residual() {
    let c0 = ColorRgb::new(220, 40, 40);
    let c1 = ColorRgb::new(40, 40, 220);
    let w = 12usize;
    let h = 12usize;
    let mut indices = vec![0u8; w * h];
    for y in 0..h {
        for x in 6..w {
            indices[y * w + x] = 1;
        }
    }
    let raster = IndexedRaster {
        width: w,
        height: h,
        palette: vec![c0, c1],
        indices,
    };

    // T-junction graph with slightly displaced shared boundary (x = 5.6 instead of 6.0).
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: Point2D::new(0.0, 0.0),
            valence: 3,
            pinned: true,
            ..Default::default()
        },
        GraphNode {
            id: 1,
            pos: Point2D::new(5.6, 0.0),
            valence: 3,
            pinned: false,
            ..Default::default()
        },
        GraphNode {
            id: 2,
            pos: Point2D::new(5.6, 12.0),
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
            samples: vec![Point2D::new(0.0, 0.0), Point2D::new(5.6, 0.0)],
            left_region: Some(0),
            ..Default::default()
        },
        GraphChain {
            id: 1,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(5.6, 0.0),
                Point2D::new(5.5, 4.0),
                Point2D::new(5.5, 8.0),
                Point2D::new(5.6, 12.0),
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
                Point2D::new(5.6, 12.0),
                Point2D::new(0.0, 12.0),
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
                Point2D::new(5.6, 0.0),
                Point2D::new(12.0, 0.0),
                Point2D::new(12.0, 12.0),
                Point2D::new(5.6, 12.0),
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
            signed_area: 67.2,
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
            signed_area: 76.8,
            ..Default::default()
        },
    ];
    let graph = VectorGraph {
        width: w,
        height: h,
        palette: vec![c0, c1],
        nodes,
        chains,
        regions,
        ..VectorGraph::default()
    };

    let (opt1, rep1) = fit_and_optimize_graph(&graph, &raster, None, 0.2).expect("opt1");
    let (opt2, rep2) = fit_and_optimize_graph(&graph, &raster, None, 0.2).expect("opt2");
    assert_eq!(opt1, opt2);
    assert_eq!(rep1, rep2);
    assert!(opt1.validate_watertightness().is_ok());
    assert!(rep1.vis_rmse.is_finite() && rep1.vis_rmse > 0.0);
    assert!(rep1.max_residual.is_finite() && rep1.max_residual > 0.0);

    // Ensure no self-intersection on adjacent segments.
    for chain in &opt1.chains {
        for seg in &chain.segments {
            assert!(seg.p0.x.is_finite() && seg.p3.y.is_finite());
        }
        for pair in chain.segments.windows(2) {
            assert!(prior_energy_pair(&pair[0], &pair[1]).is_some());
        }
    }
    // Verify self-intersecting pair is rejected.
    let twist_a = BezierSegment {
        p0: Point2D::new(0.0, 0.0),
        p1: Point2D::new(5.0, 5.0),
        p2: Point2D::new(0.0, 5.0),
        p3: Point2D::new(5.0, 0.0),
    };
    let twist_b = BezierSegment {
        p0: Point2D::new(5.0, 0.0),
        p1: Point2D::new(0.0, 2.0),
        p2: Point2D::new(5.0, 4.0),
        p3: Point2D::new(0.0, 1.0),
    };
    assert!(prior_energy_pair(&twist_a, &twist_b).is_none());
}
