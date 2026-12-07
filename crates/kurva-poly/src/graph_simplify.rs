//! Single-pass shared-chain simplification on [`VectorGraph`].

use crate::micro_corner::chain_oklab_contrast;
use crate::polyfit_dp::polyfit_simplify_chain_with_contrast;
use crate::regularity::apply_global_regularity;
use crate::PolyError;
use kurva_types::{Point2D, VectorGraph};

const DEDUP_EPS: f64 = 1.0e-9;

/// Simplify every canonical [`GraphChain`] once while keeping shared nodes locked,
/// then apply the global geometric regularity solver.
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
    if out.is_pixel_art {
        for idx in 0..out.chains.len() {
            let start_pos = out.nodes[out.chains[idx].start_node].pos;
            let end_pos = out.nodes[out.chains[idx].end_node].pos;
            let raw = dedup_chain(&out.chains[idx].samples, start_pos, end_pos);
            let mut pts = thin_strictly_collinear(&raw);
            if let Some(first) = pts.first_mut() {
                *first = start_pos;
            }
            if let Some(last) = pts.last_mut() {
                *last = end_pos;
            }
            out.chains[idx].samples = pts;
            out.chains[idx].is_corner_start = true;
            out.chains[idx].is_corner_end = true;
            out.chains[idx].inflection_indices.clear();
        }
        return Ok(out);
    }
    let clearance_sq = (epsilon * 0.25).min(0.15).powi(2);

    for idx in 0..out.chains.len() {
        let start_pos = out.nodes[out.chains[idx].start_node].pos;
        let end_pos = out.nodes[out.chains[idx].end_node].pos;
        let delta_l = chain_oklab_contrast(&out, &out.chains[idx]);

        let raw = dedup_chain(&out.chains[idx].samples, start_pos, end_pos);
        let res = polyfit_simplify_chain_with_contrast(
            &raw,
            epsilon,
            clearance_sq,
            &out.nodes,
            &out.chains[idx],
            corner_threshold_deg,
            delta_l,
        );
        let mut pts = res.samples;
        if let Some(first) = pts.first_mut() {
            *first = start_pos;
        }
        if let Some(last) = pts.last_mut() {
            *last = end_pos;
        }
        out.chains[idx].samples = pts;
        out.chains[idx].is_corner_start = res.is_corner_start;
        out.chains[idx].is_corner_end = res.is_corner_end;
        out.chains[idx].inflection_indices = res.inflection_indices;
    }

    apply_global_regularity(&mut out);
    crate::bilateral_sym::apply_selective_bilateral_symmetry(&mut out);
    let _ = crate::primitives_fit::extract_graph_primitives(&mut out, epsilon.min(0.35));
    for chain in &mut out.chains {
        chain.primitives.clear();
    }
    Ok(out)
}

fn thin_strictly_collinear(pts: &[Point2D<f64>]) -> Vec<Point2D<f64>> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len());
    out.push(pts[0]);
    for i in 1..(pts.len() - 1) {
        let a = *out.last().unwrap_or(&pts[0]);
        let b = pts[i];
        let c = pts[i + 1];
        let cross = ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs();
        let ac_len = a.distance(c);
        if cross > 1.0e-9 * ac_len.max(1.0) {
            out.push(b);
        }
    }
    out.push(pts[pts.len() - 1]);
    out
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

#[cfg(test)]
#[path = "graph_simplify_tests.rs"]
mod tests;
