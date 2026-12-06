use super::*;
use crate::reverse_bezier;

fn sample_two_region_graph() -> VectorGraph {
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
        GraphNode {
            id: 3,
            pos: Point2D::new(0.0, 10.0),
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
            samples: vec![Point2D::new(5.0, 0.0), Point2D::new(5.0, 10.0)],
            segments: vec![BezierSegment {
                p0: Point2D::new(5.0, 0.0),
                p1: Point2D::new(5.2, 3.3),
                p2: Point2D::new(4.8, 6.7),
                p3: Point2D::new(5.0, 10.0),
            }],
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
        ..Default::default()
    }
}

#[test]
fn watertightness_accepts_valid_and_rejects_broken_graphs() {
    let valid = sample_two_region_graph();
    assert!(valid.validate_watertightness().is_ok());

    let mut bad_nan = valid.clone();
    bad_nan.nodes[0].pos.x = f64::NAN;
    assert!(bad_nan.validate_watertightness().is_err());

    let mut bad_side = valid.clone();
    bad_side.chains[1].right_region = None;
    assert!(bad_side.validate_watertightness().is_err());

    let mut bad_loop = valid.clone();
    bad_loop.regions[0].outer[1].reversed = true;
    assert!(bad_loop.validate_watertightness().is_err());
}

#[test]
fn to_vector_paths_preserves_bit_identical_reversed_beziers() {
    let graph = sample_two_region_graph();
    let paths = graph.to_vector_paths();
    assert_eq!(paths.len(), 2);
    let forward_seg = paths[0].segments[1];
    let reversed_seg = paths[1].segments[3];
    assert!(reversed_seg.p0.to_bits_eq(forward_seg.p3));
    assert_eq!(reversed_seg, reverse_bezier(forward_seg));
}

trait BitsEq {
    fn to_bits_eq(self, other: Self) -> bool;
}

impl BitsEq for Point2D<f64> {
    fn to_bits_eq(self, other: Self) -> bool {
        self.x.to_bits() == other.x.to_bits() && self.y.to_bits() == other.y.to_bits()
    }
}

#[test]
fn serde_default_round_trip_from_empty_json() {
    let g: VectorGraph = serde_json::from_str("{}").expect("empty json");
    assert_eq!(g.width, 0);
    let json = serde_json::to_string(&sample_two_region_graph()).expect("serialize");
    let decoded: VectorGraph = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, sample_two_region_graph());
}
