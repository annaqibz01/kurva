use super::*;
use kurva_types::{DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion};

fn make_split_rect_graph(split_x: f64) -> VectorGraph {
    let c0 = ColorRgb::new(255, 0, 0);
    let c1 = ColorRgb::new(0, 0, 255);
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
            pos: Point2D::new(split_x, 0.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
        GraphNode {
            id: 2,
            pos: Point2D::new(split_x, 10.0),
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
            samples: vec![Point2D::new(0.0, 0.0), Point2D::new(split_x, 0.0)],
            left_region: Some(0),
            right_region: None,
            ..Default::default()
        },
        GraphChain {
            id: 1,
            start_node: 1,
            end_node: 2,
            samples: vec![Point2D::new(split_x, 0.0), Point2D::new(split_x, 10.0)],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        },
        GraphChain {
            id: 2,
            start_node: 2,
            end_node: 0,
            samples: vec![
                Point2D::new(split_x, 10.0),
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
                Point2D::new(split_x, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(split_x, 10.0),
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
            signed_area: split_x * 10.0,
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
            signed_area: (10.0 - split_x) * 10.0,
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
        ..Default::default()
    }
}

fn make_split_rgba(split_x: usize) -> Vec<u8> {
    let mut rgba = vec![0u8; 10 * 10 * 4];
    for y in 0..10 {
        for x in 0..10 {
            let base = (y * 10 + x) * 4;
            if x < split_x {
                rgba[base] = 255;
            } else {
                rgba[base + 2] = 255;
            }
            rgba[base + 3] = 255;
        }
    }
    rgba
}

#[test]
fn visual_critic_is_zero_on_exact_match_and_monotonic_on_displacement() {
    let rgba = make_split_rgba(5);
    let exact = evaluate_graph_vis_rmse(&make_split_rect_graph(5.0), &rgba);
    assert_eq!(exact.vis_rmse, 0.0);
    assert_eq!(exact.max_residual, 0.0);

    let shift1 = evaluate_graph_vis_rmse(&make_split_rect_graph(6.0), &rgba);
    let shift2 = evaluate_graph_vis_rmse(&make_split_rect_graph(7.0), &rgba);
    assert!(shift1.vis_rmse.is_finite() && shift1.vis_rmse > 0.0);
    assert!(shift2.vis_rmse > shift1.vis_rmse);
}
