//! Single-pass shared-chain simplification on [`VectorGraph`].

use crate::PolyError;
use kurva_types::{GraphChain, GraphNode, Point2D, VectorGraph};

const DEDUP_EPS: f64 = 1.0e-9;

/// Simplify every canonical [`GraphChain`] once while keeping shared nodes locked.
pub fn simplify_graph(
    graph: &VectorGraph,
    epsilon: f64,
    corner_threshold_deg: f64,
) -> Result<VectorGraph, PolyError> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(PolyError::InvalidParameter("epsilon"));
    }
    if !corner_threshold_deg.is_finite()
        || corner_threshold_deg <= 0.0
        || corner_threshold_deg > 180.0
    {
        return Err(PolyError::InvalidParameter("corner_threshold_deg"));
    }
    for n in &graph.nodes {
        if !n.pos.x.is_finite() || !n.pos.y.is_finite() {
            return Err(PolyError::InvalidParameter("node_pos"));
        }
    }
    for c in &graph.chains {
        if c.start_node >= graph.nodes.len() || c.end_node >= graph.nodes.len() {
            return Err(PolyError::InvalidParameter("chain_node"));
        }
        if !c.samples.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
            return Err(PolyError::InvalidParameter("chain_sample"));
        }
    }

    let mut out = graph.clone();
    let cos_thresh = corner_threshold_deg.to_radians().cos();
    let clearance_sq = (epsilon * 0.25).min(0.15).powi(2);

    for idx in 0..out.chains.len() {
        let start_pos = out.nodes[out.chains[idx].start_node].pos;
        let end_pos = out.nodes[out.chains[idx].end_node].pos;
        let is_closed = out.chains[idx].start_node == out.chains[idx].end_node;

        let mut pts = dedup_chain(&out.chains[idx].samples, start_pos, end_pos);
        if pts.len() > 2 {
            let mut keep = vec![false; pts.len()];
            keep[0] = true;
            keep[pts.len() - 1] = true;
            let ctx = DpCtx {
                eps: epsilon,
                clearance_sq,
                nodes: &out.nodes,
                chain: &out.chains[idx],
            };
            if is_closed && pts.len() >= 4 {
                let far = farthest_index(&pts, pts[0]);
                keep[far] = true;
                dp_clearance(&pts, 0, far, &ctx, &mut keep);
                dp_clearance(&pts, far, pts.len() - 1, &ctx, &mut keep);
            } else {
                mark_corners(&pts, cos_thresh, &mut keep);
                let mut anchor = 0;
                for i in 1..pts.len() {
                    if keep[i] {
                        dp_clearance(&pts, anchor, i, &ctx, &mut keep);
                        anchor = i;
                    }
                }
            }
            pts = pts
                .into_iter()
                .zip(keep)
                .filter_map(|(p, k)| k.then_some(p))
                .collect();
        }
        if let Some(first) = pts.first_mut() {
            *first = start_pos;
        }
        if let Some(last) = pts.last_mut() {
            *last = end_pos;
        }
        out.chains[idx].samples = pts;
        out.chains[idx].is_corner_start = out.nodes[out.chains[idx].start_node].valence >= 3;
        out.chains[idx].is_corner_end = out.nodes[out.chains[idx].end_node].valence >= 3;
    }
    Ok(out)
}

fn dedup_chain(
    samples: &[Point2D<f64>],
    start: Point2D<f64>,
    end: Point2D<f64>,
) -> Vec<Point2D<f64>> {
    if samples.len() <= 2 {
        return vec![start, end];
    }
    let mut out = Vec::with_capacity(samples.len());
    out.push(start);
    for &p in &samples[1..samples.len() - 1] {
        if out
            .last()
            .is_some_and(|&prev| prev.distance_squared(p) > DEDUP_EPS * DEDUP_EPS)
        {
            out.push(p);
        }
    }
    out.push(end);
    out
}

fn farthest_index(pts: &[Point2D<f64>], origin: Point2D<f64>) -> usize {
    let mut best_i = 1;
    let mut best_d = -1.0;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = origin.distance_squared(p);
        if d > best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

fn mark_corners(pts: &[Point2D<f64>], cos_thresh: f64, keep: &mut [bool]) {
    for i in 1..pts.len().saturating_sub(1) {
        let (ax, ay) = (pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
        let (bx, by) = (pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
        let la = (ax * ax + ay * ay).sqrt();
        let lb = (bx * bx + by * by).sqrt();
        if la > DEDUP_EPS && lb > DEDUP_EPS {
            let dot = (ax * bx + ay * by) / (la * lb);
            if dot <= cos_thresh {
                keep[i] = true;
            }
        }
    }
}

struct DpCtx<'a> {
    eps: f64,
    clearance_sq: f64,
    nodes: &'a [GraphNode],
    chain: &'a GraphChain,
}

fn dp_clearance(
    pts: &[Point2D<f64>],
    start: usize,
    end: usize,
    ctx: &DpCtx<'_>,
    keep: &mut [bool],
) {
    if end <= start + 1 {
        return;
    }
    let (a, b) = (pts[start], pts[end]);
    let mut max_d = -1.0;
    let mut split = start;
    for (i, &p) in pts.iter().enumerate().take(end).skip(start + 1) {
        let d = point_seg_dist(p, a, b);
        if d > max_d {
            max_d = d;
            split = i;
        }
    }
    let violates_node = ctx.clearance_sq > 0.0
        && ctx.nodes.iter().any(|n| {
            n.id != ctx.chain.start_node
                && n.id != ctx.chain.end_node
                && point_seg_dist_sq(n.pos, a, b) < ctx.clearance_sq
        });
    if max_d > ctx.eps || violates_node {
        keep[split] = true;
        dp_clearance(pts, start, split, ctx, keep);
        dp_clearance(pts, split, end, ctx, keep);
    }
}

fn point_seg_dist(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    point_seg_dist_sq(p, a, b).sqrt()
}

fn point_seg_dist_sq(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1.0e-18 {
        return p.distance_squared(a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let proj = Point2D::new(a.x + t * dx, a.y + t * dy);
    p.distance_squared(proj)
}

#[cfg(test)]
#[path = "graph_simplify_tests.rs"]
mod tests;
