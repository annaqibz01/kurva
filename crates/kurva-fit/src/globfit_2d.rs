//! GlobFit 2D global relation graph builder and transitive closure pruning.

use std::f64::consts::PI;

use kurva_types::{CurvePrimitive, Point2D, VectorGraph};

use crate::globfit_solve::{
    collapse_collinear_segments, enforce_kanizsa_continuations, solve_concentric_and_radii,
    solve_equal_stroke_widths, solve_orientation_and_collinear,
};

const MAX_CENTER_CLUSTER_PX: f64 = 1.25;
const MAX_RADIUS_CLUSTER_PX: f64 = 0.75;
const MAX_ANGLE_TOL_RAD: f64 = 3.0 * PI / 180.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationKind {
    Parallel,
    Orthogonal,
    Collinear,
    Concentric,
    EqualRadius,
    EqualStrokeWidth,
    KanizsaContinuation,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelationEdge {
    pub a: usize,
    pub b: usize,
    pub kind: RelationKind,
    pub residual: f64,
}

#[derive(Debug, Clone, Default)]
pub struct GlobFitReport {
    pub relations_found: usize,
    pub relations_pruned: usize,
    pub segments_collapsed: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ArcRec {
    pub chain_idx: usize,
    pub prim_idx: usize,
    pub center: Point2D<f64>,
    pub radius: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct LineRec {
    pub chain_idx: usize,
    pub seg_idx: usize,
    pub mid: Point2D<f64>,
    pub angle: f64,
    pub len: f64,
}

/// Solve global geometric relations, prune inconsistent cycles, and collapse redundant segments.
pub fn solve_globfit_2d(graph: &mut VectorGraph) -> GlobFitReport {
    if graph.is_pixel_art || graph.chains.is_empty() {
        return GlobFitReport::default();
    }
    let mut report = GlobFitReport::default();
    let arcs = collect_arc_records(graph);
    let lines = collect_line_records(graph);
    let mut edges = Vec::new();
    build_arc_relations(&arcs, &mut edges);
    build_line_relations(&lines, &mut edges);
    report.relations_found = edges.len();

    let pruned = prune_conflicting_relations(&edges);
    report.relations_pruned = edges.len().saturating_sub(pruned.len());

    solve_concentric_and_radii(graph, &arcs, &pruned);
    solve_orientation_and_collinear(graph, &lines, &pruned);
    solve_equal_stroke_widths(graph);
    enforce_kanizsa_continuations(graph);
    report.segments_collapsed = collapse_collinear_segments(graph);
    report
}

fn collect_arc_records(graph: &VectorGraph) -> Vec<ArcRec> {
    let mut out = Vec::new();
    for (ci, ch) in graph.chains.iter().enumerate() {
        for (pi, prim) in ch.primitives.iter().enumerate() {
            if let CurvePrimitive::CircularArc { center, radius, .. } = *prim {
                out.push(ArcRec {
                    chain_idx: ci,
                    prim_idx: pi,
                    center,
                    radius,
                });
            }
        }
    }
    out
}

fn collect_line_records(graph: &VectorGraph) -> Vec<LineRec> {
    let mut out = Vec::new();
    for (ci, ch) in graph.chains.iter().enumerate() {
        for (si, &seg) in ch.segments.iter().enumerate() {
            if crate::graph_fit::is_collinear_bezier(seg) {
                let (dx, dy) = (seg.p3.x - seg.p0.x, seg.p3.y - seg.p0.y);
                let len = dx.hypot(dy);
                if len >= 2.0 {
                    let mut angle = dy.atan2(dx).rem_euclid(PI);
                    if (angle - PI).abs() < 1e-6 {
                        angle = 0.0;
                    }
                    out.push(LineRec {
                        chain_idx: ci,
                        seg_idx: si,
                        mid: Point2D::new(0.5 * (seg.p0.x + seg.p3.x), 0.5 * (seg.p0.y + seg.p3.y)),
                        angle,
                        len,
                    });
                }
            }
        }
    }
    out
}

fn build_arc_relations(arcs: &[ArcRec], edges: &mut Vec<RelationEdge>) {
    for i in 0..arcs.len() {
        for j in (i + 1)..arcs.len() {
            let d = arcs[i].center.distance(arcs[j].center);
            if d <= MAX_CENTER_CLUSTER_PX {
                edges.push(RelationEdge {
                    a: i,
                    b: j,
                    kind: RelationKind::Concentric,
                    residual: d,
                });
            }
            let dr = (arcs[i].radius - arcs[j].radius).abs();
            if dr <= MAX_RADIUS_CLUSTER_PX {
                edges.push(RelationEdge {
                    a: i,
                    b: j,
                    kind: RelationKind::EqualRadius,
                    residual: dr,
                });
            }
        }
    }
}

fn build_line_relations(lines: &[LineRec], edges: &mut Vec<RelationEdge>) {
    for i in 0..lines.len() {
        for j in (i + 1)..lines.len() {
            let da = angle_diff_mod_pi(lines[i].angle, lines[j].angle);
            if da <= MAX_ANGLE_TOL_RAD {
                let (nx, ny) = (-lines[i].angle.sin(), lines[i].angle.cos());
                let perp = ((lines[j].mid.x - lines[i].mid.x) * nx
                    + (lines[j].mid.y - lines[i].mid.y) * ny)
                    .abs();
                let kind = if perp <= 0.6 {
                    RelationKind::Collinear
                } else {
                    RelationKind::Parallel
                };
                edges.push(RelationEdge {
                    a: i,
                    b: j,
                    kind,
                    residual: da,
                });
            } else if (da - PI * 0.5).abs() <= MAX_ANGLE_TOL_RAD {
                edges.push(RelationEdge {
                    a: i,
                    b: j,
                    kind: RelationKind::Orthogonal,
                    residual: (da - PI * 0.5).abs(),
                });
            }
        }
    }
}

/// Transitive closure & cycle consistency pruning: drop conflicting Parallel/Orthogonal edges.
pub(crate) fn prune_conflicting_relations(edges: &[RelationEdge]) -> Vec<RelationEdge> {
    let mut sorted = edges.to_vec();
    sorted.sort_by(|x, y| x.residual.total_cmp(&y.residual));
    let mut kept: Vec<RelationEdge> = Vec::with_capacity(sorted.len());
    for e in sorted {
        let conflict = match e.kind {
            RelationKind::Parallel | RelationKind::Collinear => kept.iter().any(|k| {
                k.kind == RelationKind::Orthogonal
                    && ((k.a == e.a && k.b == e.b) || (k.a == e.b && k.b == e.a))
            }),
            RelationKind::Orthogonal => kept.iter().any(|k| {
                matches!(k.kind, RelationKind::Parallel | RelationKind::Collinear)
                    && ((k.a == e.a && k.b == e.b) || (k.a == e.b && k.b == e.a))
            }),
            _ => false,
        };
        if !conflict {
            kept.push(e);
        }
    }
    kept
}

fn angle_diff_mod_pi(a: f64, b: f64) -> f64 {
    let d = (a - b).abs().rem_euclid(PI);
    d.min(PI - d)
}
