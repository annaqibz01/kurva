//! Unit tests for Region Supporting Tree ordering and exact primitive SVG emission.

use kurva_types::{
    BezierSegment, ColorRgb, DirectedChainRef, GraphChain, GraphNode, GraphRegion, Point2D,
    RecognizedShape, VectorGraph,
};

use crate::primitive_emit::try_format_region_primitive;
use crate::supporting_tree::ordered_regions_supporting_tree;

fn rect_chain(id: usize, x0: f64, y0: f64, x1: f64, y1: f64) -> GraphChain {
    GraphChain {
        id,
        start_node: id,
        end_node: id,
        samples: vec![
            Point2D::new(x0, y0),
            Point2D::new(x1, y0),
            Point2D::new(x1, y1),
            Point2D::new(x0, y1),
            Point2D::new(x0, y0),
        ],
        ..Default::default()
    }
}

#[test]
fn supporting_tree_orders_parent_before_contained_child() {
    let graph = VectorGraph {
        width: 100,
        height: 100,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(0.0, 0.0),
                valence: 2,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(20.0, 20.0),
                valence: 2,
                ..Default::default()
            },
        ],
        chains: vec![
            rect_chain(0, 0.0, 0.0, 100.0, 100.0),
            rect_chain(1, 20.0, 20.0, 60.0, 60.0),
        ],
        regions: vec![
            GraphRegion {
                id: 1,
                color: ColorRgb::new(255, 0, 0),
                outer: vec![DirectedChainRef {
                    chain_id: 1,
                    reversed: false,
                }],
                signed_area: 1600.0,
                parent_region: Some(0),
                ..Default::default()
            },
            GraphRegion {
                id: 0,
                color: ColorRgb::new(0, 0, 255),
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                signed_area: 10000.0,
                parent_region: None,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let order = ordered_regions_supporting_tree(&graph);
    assert_eq!(order, vec![1, 0]);
}

#[test]
fn primitive_emit_formats_exact_circle_element() {
    let segs = vec![
        BezierSegment {
            p0: Point2D::new(60.0, 50.0),
            p1: Point2D::new(60.0, 55.5),
            p2: Point2D::new(55.5, 60.0),
            p3: Point2D::new(50.0, 60.0),
        },
        BezierSegment {
            p0: Point2D::new(50.0, 60.0),
            p1: Point2D::new(44.5, 60.0),
            p2: Point2D::new(40.0, 55.5),
            p3: Point2D::new(40.0, 50.0),
        },
        BezierSegment {
            p0: Point2D::new(40.0, 50.0),
            p1: Point2D::new(40.0, 44.5),
            p2: Point2D::new(44.5, 40.0),
            p3: Point2D::new(50.0, 40.0),
        },
        BezierSegment {
            p0: Point2D::new(50.0, 40.0),
            p1: Point2D::new(55.5, 40.0),
            p2: Point2D::new(60.0, 44.5),
            p3: Point2D::new(60.0, 50.0),
        },
    ];
    let graph = VectorGraph {
        width: 100,
        height: 100,
        chains: vec![GraphChain {
            id: 0,
            segments: segs,
            ..Default::default()
        }],
        regions: vec![GraphRegion {
            id: 0,
            color: ColorRgb::new(16, 32, 48),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            shape: Some(RecognizedShape::Circle),
            ..Default::default()
        }],
        ..Default::default()
    };
    let elem = try_format_region_primitive(&graph, &graph.regions[0], 2).expect("circle elem");
    assert_eq!(
        elem,
        "<circle cx=\"50.00\" cy=\"50.00\" r=\"10.00\" fill=\"#102030\"/>"
    );
}
