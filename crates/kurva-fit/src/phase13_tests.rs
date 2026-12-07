//! Phase 1.3 unit tests: GlobFit 2D, micro-typography extrema guard, and SelfX = 0 sanitizer.

use std::f64::consts::TAU;

use kurva_types::{BezierSegment, CurvePrimitive, GraphChain, GraphNode, Point2D, VectorGraph};

use crate::extrema_anchor::split_segment_at_extrema;
use crate::globfit_2d::{
    prune_conflicting_relations, solve_globfit_2d, RelationEdge, RelationKind,
};
use crate::simvc_guard::sanitize_chain_self_intersections;

fn line_seg(a: Point2D<f64>, b: Point2D<f64>) -> BezierSegment {
    BezierSegment {
        p0: a,
        p1: Point2D::new(a.x + (b.x - a.x) / 3.0, a.y + (b.y - a.y) / 3.0),
        p2: Point2D::new(a.x + 2.0 * (b.x - a.x) / 3.0, a.y + 2.0 * (b.y - a.y) / 3.0),
        p3: b,
    }
}

#[test]
fn globfit_2d_solves_concentric_parallel_and_uniform_widths() {
    let mut graph = VectorGraph {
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
                pos: Point2D::new(20.0, 0.0),
                valence: 2,
                ..Default::default()
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 0,
                primitives: vec![CurvePrimitive::CircularArc {
                    center: Point2D::new(50.0, 50.0),
                    radius: 10.0,
                    start_angle: 0.0,
                    sweep_angle: TAU,
                }],
                stroke_width: Some(2.0),
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 1,
                end_node: 1,
                primitives: vec![CurvePrimitive::CircularArc {
                    center: Point2D::new(50.8, 50.4),
                    radius: 10.2,
                    start_angle: 0.0,
                    sweep_angle: TAU,
                }],
                stroke_width: Some(2.3),
                ..Default::default()
            },
            GraphChain {
                id: 2,
                start_node: 0,
                end_node: 1,
                segments: vec![
                    line_seg(Point2D::new(0.0, 0.0), Point2D::new(10.0, 0.02)),
                    line_seg(Point2D::new(10.0, 0.02), Point2D::new(20.0, 0.0)),
                ],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let rep = solve_globfit_2d(&mut graph);
    assert!(rep.relations_found >= 2);
    assert_eq!(rep.segments_collapsed, 1);
    assert_eq!(graph.chains[2].segments.len(), 1);
    assert_eq!(graph.chains[0].stroke_width, graph.chains[1].stroke_width);
    if let (
        CurvePrimitive::CircularArc { center: c0, .. },
        CurvePrimitive::CircularArc { center: c1, .. },
    ) = (graph.chains[0].primitives[0], graph.chains[1].primitives[0])
    {
        assert!(c0.distance(c1) < 1.0e-6);
    } else {
        panic!("expected circular arcs");
    }
}

#[test]
fn globfit_prunes_conflicting_parallel_and_orthogonal_edges() {
    let edges = vec![
        RelationEdge {
            a: 0,
            b: 1,
            kind: RelationKind::Parallel,
            residual: 0.01,
        },
        RelationEdge {
            a: 0,
            b: 1,
            kind: RelationKind::Orthogonal,
            residual: 0.25,
        },
    ];
    let kept = prune_conflicting_relations(&edges);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].kind, RelationKind::Parallel);
}

#[test]
fn micro_typography_extrema_guard_skips_tiny_1px_strokes() {
    let tiny = BezierSegment {
        p0: Point2D::new(10.0, 10.0),
        p1: Point2D::new(10.7, 10.6),
        p2: Point2D::new(11.3, 10.6),
        p3: Point2D::new(12.0, 10.0),
    };
    let mut out = Vec::new();
    let snapped = split_segment_at_extrema(tiny, &mut out);
    assert!(!snapped);
    assert_eq!(out.len(), 1);
}

#[test]
fn simvc_guard_collapses_adjacent_straight_hairpin_foldback() {
    let mut chain = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 1,
        segments: vec![
            BezierSegment {
                p0: Point2D::new(0.0, 0.0),
                p1: Point2D::new(8.0, 3.0),
                p2: Point2D::new(12.0, -3.0),
                p3: Point2D::new(10.0, 0.0),
            },
            line_seg(Point2D::new(10.0, 0.0), Point2D::new(4.0, 0.5)),
        ],
        ..Default::default()
    };
    sanitize_chain_self_intersections(&mut chain);
    assert!(!crate::simvc_guard::pair_self_intersects(
        &chain.segments[0],
        &chain.segments[1]
    ));
}
