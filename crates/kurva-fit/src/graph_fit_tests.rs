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
        ..VectorGraph::default()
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

#[test]
fn circle_primitive_preserved_with_zero_drift() {
    let c0 = ColorRgb::new(20, 20, 20);
    let c1 = ColorRgb::new(230, 230, 230);
    let (w, h) = (32, 32);
    let mut indices = vec![0u8; w * h];
    let mut samples = Vec::new();
    for i in 0..48 {
        let a = 2.0 * std::f64::consts::PI * (i as f64) / 48.0;
        samples.push(Point2D::new(16.0 + 10.0 * a.cos(), 16.0 + 10.0 * a.sin()));
    }
    samples.push(samples[0]);
    for y in 0..h {
        for x in 0..w {
            if ((x as f64 + 0.5 - 16.0).powi(2) + (y as f64 + 0.5 - 16.0).powi(2)) <= 100.0 {
                indices[y * w + x] = 1;
            }
        }
    }
    let raster = kurva_types::IndexedRaster {
        width: w,
        height: h,
        palette: vec![c0, c1],
        indices,
    };
    let graph = VectorGraph {
        width: w,
        height: h,
        palette: vec![c0, c1],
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
            left_region: Some(1),
            right_region: Some(0),
            ..Default::default()
        }],
        regions: vec![GraphRegion {
            id: 1,
            color: c1,
            fill: FillStyle::Solid(c1),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            signed_area: 314.0,
            ..Default::default()
        }],
        ..VectorGraph::default()
    };
    let fitted_only = fit_graph(&graph, 0.25).expect("fit_graph");
    let (opt, _) = crate::fit_and_optimize_graph(&graph, &raster, None, 0.25).expect("opt");
    assert_eq!(opt.chains[0].segments.len(), 4);
    assert!(!opt.chains[0].primitives.is_empty());
    assert_eq!(opt.chains[0].segments, fitted_only.chains[0].segments);
}
