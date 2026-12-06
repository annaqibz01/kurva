use super::*;
use kurva_types::{ColorRgb, DirectedChainRef, FillStyle, GraphNode, GraphRegion};

fn make_t_junction_graph() -> VectorGraph {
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
            samples: vec![Point2D::new(0.0, 0.0), Point2D::new(5.0, 0.0)],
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
                Point2D::new(5.5, 3.0),
                Point2D::new(4.5, 7.0),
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
            signed_area: 50.0,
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
            signed_area: 50.0,
            ..Default::default()
        },
    ];
    VectorGraph {
        width: 10,
        height: 10,
        palette: vec![c0, c1],
        nodes,
        chains,
        regions,
    }
}

#[test]
fn fit_graph_guarantees_zero_twin_gaps_and_reversal_equivariance() {
    let g = make_t_junction_graph();
    let fitted = fit_graph(&g, 0.25).expect("fit graph");
    assert!(fitted.validate_watertightness().is_ok());

    let mut g_rev = g.clone();
    let c1 = &mut g_rev.chains[1];
    c1.samples.reverse();
    std::mem::swap(&mut c1.start_node, &mut c1.end_node);
    std::mem::swap(&mut c1.left_region, &mut c1.right_region);
    g_rev.regions[0].outer[1].reversed = true;
    g_rev.regions[1].outer[1].reversed = false;

    let fitted_rev = fit_graph(&g_rev, 0.25).expect("fit rev");
    let fwd = &fitted.chains[1].segments;
    let rev = &fitted_rev.chains[1].segments;
    assert_eq!(fwd.len(), rev.len());
    for (a, b) in fwd.iter().zip(rev.iter().rev()) {
        assert_eq!(reverse_segment(*a), *b);
    }
}

#[test]
fn fit_graph_rejects_degenerate_and_non_finite_chains() {
    let mut g = make_t_junction_graph();
    g.chains[0].samples.truncate(1);
    assert!(fit_graph(&g, 0.25).is_err());

    let mut g_nan = make_t_junction_graph();
    g_nan.chains[0].samples[0].x = f64::INFINITY;
    assert!(fit_graph(&g_nan, 0.25).is_err());
    assert!(fit_graph(&make_t_junction_graph(), 0.0).is_err());
}
