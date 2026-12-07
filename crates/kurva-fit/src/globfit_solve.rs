//! Joint parameter solver, Kanizsa T-junction continuation, and collinear collapse for GlobFit 2D.

use std::f64::consts::PI;

use kurva_types::{BezierSegment, CurvePrimitive, Point2D, VectorGraph};

use crate::globfit_2d::{ArcRec, LineRec, RelationEdge, RelationKind};

const KANIZSA_TOL_RAD: f64 = 12.0 * PI / 180.0;

pub(crate) fn solve_concentric_and_radii(
    graph: &mut VectorGraph,
    arcs: &[ArcRec],
    edges: &[RelationEdge],
) {
    if arcs.is_empty() {
        return;
    }
    let mut parent: Vec<usize> = (0..arcs.len()).collect();
    for e in edges {
        if e.kind == RelationKind::Concentric {
            union(&mut parent, e.a, e.b);
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); arcs.len()];
    for i in 0..arcs.len() {
        groups[find(&mut parent, i)].push(i);
    }
    for g in groups {
        if g.len() < 2 {
            continue;
        }
        let cx = g.iter().map(|&i| arcs[i].center.x).sum::<f64>() / g.len() as f64;
        let cy = g.iter().map(|&i| arcs[i].center.y).sum::<f64>() / g.len() as f64;
        for &i in &g {
            let rec = arcs[i];
            if let Some(CurvePrimitive::CircularArc { center, .. }) =
                graph.chains[rec.chain_idx].primitives.get_mut(rec.prim_idx)
            {
                *center = Point2D::new(cx, cy);
            }
        }
    }
}

pub(crate) fn solve_orientation_and_collinear(
    graph: &mut VectorGraph,
    lines: &[LineRec],
    edges: &[RelationEdge],
) {
    if lines.is_empty() {
        return;
    }
    let mut parent: Vec<usize> = (0..lines.len()).collect();
    for e in edges {
        if matches!(e.kind, RelationKind::Parallel | RelationKind::Collinear) {
            union(&mut parent, e.a, e.b);
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); lines.len()];
    for i in 0..lines.len() {
        groups[find(&mut parent, i)].push(i);
    }
    for g in groups {
        if g.len() < 2 {
            continue;
        }
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for &i in &g {
            let a2 = 2.0 * lines[i].angle;
            sx += lines[i].len * a2.cos();
            sy += lines[i].len * a2.sin();
        }
        let target_angle = snap_cardinal_or_45((0.5 * sy.atan2(sx)).rem_euclid(PI));
        let (ca, sa) = (target_angle.cos(), target_angle.sin());
        for &i in &g {
            let rec = lines[i];
            let ch = &mut graph.chains[rec.chain_idx];
            if ch.segments.len() <= 1 || rec.seg_idx == 0 || rec.seg_idx + 1 >= ch.segments.len() {
                continue;
            }
            let seg = ch.segments[rec.seg_idx];
            let half = 0.5 * rec.len;
            let dir = if (seg.p3.x - seg.p0.x) * ca + (seg.p3.y - seg.p0.y) * sa >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let na = Point2D::new(rec.mid.x - dir * half * ca, rec.mid.y - dir * half * sa);
            let nb = Point2D::new(rec.mid.x + dir * half * ca, rec.mid.y + dir * half * sa);
            if seg.p0.distance(na) <= 0.10 && seg.p3.distance(nb) <= 0.10 {
                ch.segments[rec.seg_idx] = straight_bezier(na, nb);
                ch.segments[rec.seg_idx - 1].p3 = na;
                ch.segments[rec.seg_idx + 1].p0 = nb;
            }
        }
    }
}

pub(crate) fn solve_equal_stroke_widths(graph: &mut VectorGraph) {
    let mut widths: Vec<(usize, f64)> = graph
        .chains
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.stroke_width.map(|w| (i, w)))
        .collect();
    if widths.len() < 2 {
        return;
    }
    widths.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut start = 0usize;
    while start < widths.len() {
        let mut end = start + 1;
        while end < widths.len() && (widths[end].1 - widths[start].1).abs() <= 0.5 {
            end += 1;
        }
        if end - start >= 2 {
            let mean = widths[start..end].iter().map(|x| x.1).sum::<f64>() / (end - start) as f64;
            for &(ci, _) in &widths[start..end] {
                graph.chains[ci].stroke_width = Some(mean);
            }
        }
        start = end;
    }
}

pub(crate) fn enforce_kanizsa_continuations(graph: &mut VectorGraph) {
    for node in &graph.nodes {
        if node.valence < 3 {
            continue;
        }
        let mut incident: Vec<(usize, bool, Point2D<f64>)> = Vec::new();
        for (ci, ch) in graph.chains.iter().enumerate() {
            if ch.segments.is_empty() {
                continue;
            }
            if ch.start_node == node.id {
                let s = ch.segments[0];
                incident.push((ci, true, Point2D::new(s.p3.x - s.p0.x, s.p3.y - s.p0.y)));
            } else if ch.end_node == node.id {
                let s = ch.segments[ch.segments.len() - 1];
                incident.push((ci, false, Point2D::new(s.p0.x - s.p3.x, s.p0.y - s.p3.y)));
            }
        }
        for i in 0..incident.len() {
            for j in (i + 1)..incident.len() {
                let (ci, si, di) = incident[i];
                let (cj, sj, dj) = incident[j];
                let (li, lj) = (di.x.hypot(di.y), dj.x.hypot(dj.y));
                if li < 1.0 || lj < 1.0 {
                    continue;
                }
                let cos_t = ((di.x * dj.x + di.y * dj.y) / (li * lj)).clamp(-1.0, 1.0);
                if (PI - cos_t.acos()).abs() <= KANIZSA_TOL_RAD {
                    let avg = Point2D::new(di.x / li - dj.x / lj, di.y / li - dj.y / lj);
                    let al = avg.x.hypot(avg.y);
                    if al > 1e-6 {
                        let (ux, uy) = (avg.x / al, avg.y / al);
                        align_endpoint_handle(&mut graph.chains[ci], si, ux, uy);
                        align_endpoint_handle(&mut graph.chains[cj], sj, -ux, -uy);
                    }
                }
            }
        }
    }
}

fn align_endpoint_handle(chain: &mut kurva_types::GraphChain, at_start: bool, ux: f64, uy: f64) {
    if at_start {
        let s = &mut chain.segments[0];
        let len = s.p0.distance(s.p1);
        if len > 1e-6 {
            s.p1 = Point2D::new(s.p0.x + ux * len, s.p0.y + uy * len);
        }
    } else if let Some(s) = chain.segments.last_mut() {
        let len = s.p3.distance(s.p2);
        if len > 1e-6 {
            s.p2 = Point2D::new(s.p3.x + ux * len, s.p3.y + uy * len);
        }
    }
}

pub(crate) fn collapse_collinear_segments(graph: &mut VectorGraph) -> usize {
    let mut collapsed = 0usize;
    for ch in &mut graph.chains {
        if ch.segments.len() < 2 || !ch.primitives.is_empty() {
            continue;
        }
        let mut out = Vec::with_capacity(ch.segments.len());
        let mut cur = ch.segments[0];
        for &next in &ch.segments[1..] {
            let aligned = (cur.p3.x - cur.p0.x) * (next.p3.x - next.p0.x)
                + (cur.p3.y - cur.p0.y) * (next.p3.y - next.p0.y)
                > 0.0;
            if crate::graph_fit::is_collinear_bezier(cur)
                && crate::graph_fit::is_collinear_bezier(next)
                && cur.p3.distance(next.p0) <= 1e-4
                && point_line_dist(cur.p3, cur.p0, next.p3) <= 0.12
                && aligned
            {
                cur = straight_bezier(cur.p0, next.p3);
                collapsed += 1;
            } else {
                out.push(cur);
                cur = next;
            }
        }
        out.push(cur);
        ch.segments = out;
    }
    collapsed
}

fn point_line_dist(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let len = a.distance(b).max(1e-9);
    ((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)).abs() / len
}

fn straight_bezier(a: Point2D<f64>, b: Point2D<f64>) -> BezierSegment {
    let (dx, dy) = ((b.x - a.x) / 3.0, (b.y - a.y) / 3.0);
    BezierSegment {
        p0: a,
        p1: Point2D::new(a.x + dx, a.y + dy),
        p2: Point2D::new(a.x + 2.0 * dx, a.y + 2.0 * dy),
        p3: b,
    }
}

fn snap_cardinal_or_45(angle: f64) -> f64 {
    let nearest = (angle / (PI / 4.0)).round() * (PI / 4.0);
    if (angle - nearest).abs() <= 1.5 * PI / 180.0 {
        nearest.rem_euclid(PI)
    } else {
        angle
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        parent[rb] = ra;
    }
}
