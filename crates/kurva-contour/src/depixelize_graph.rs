//! VectorGraph assembly from dual Voronoi half-edges for pixel-art depixelization.

use crate::error::ContourError;
use kurva_types::{
    ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, Point2D, VectorGraph,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type QPt = (i32, i32);
pub(crate) type HalfEdgeMap = BTreeMap<(QPt, QPt), (Option<usize>, Option<usize>)>;

pub(crate) fn assemble_graph(
    half_edges: &HalfEdgeMap,
    region_colors: &[ColorRgb],
    palette: &[ColorRgb],
    scale: usize,
    orig_w: usize,
    orig_h: usize,
) -> Result<VectorGraph, ContourError> {
    let mut adj: BTreeMap<(usize, QPt), Vec<QPt>> = BTreeMap::new();
    let mut deg_map: BTreeMap<QPt, usize> = BTreeMap::new();
    for (&(a, b), &(left, _)) in half_edges {
        *deg_map.entry(a).or_default() += 1;
        if let Some(rid) = left {
            adj.entry((rid, a)).or_default().push(b);
        }
    }

    let region_loops = trace_region_loops(&adj, region_colors.len(), half_edges.len());
    let mut is_node: BTreeMap<QPt, bool> = deg_map.iter().map(|(&pt, &d)| (pt, d != 2)).collect();
    for loops in &region_loops {
        for lp in loops {
            if !lp.iter().any(|p| is_node.get(p).copied().unwrap_or(false)) {
                if let Some(&min_p) = lp.iter().min() {
                    is_node.insert(min_p, true);
                }
            }
        }
    }

    let factor = scale as f64 * 0.25;
    let to_pt = |p: QPt| Point2D::new(f64::from(p.0) * factor, f64::from(p.1) * factor);
    let mut node_ids: BTreeMap<QPt, usize> = BTreeMap::new();
    let mut nodes = Vec::new();
    let max_x = (orig_w * 4 / scale.max(1)) as i32;
    let max_y = (orig_h * 4 / scale.max(1)) as i32;
    for (&pt, &flag) in &is_node {
        if flag {
            let id = nodes.len();
            node_ids.insert(pt, id);
            nodes.push(GraphNode {
                id,
                pos: to_pt(pt),
                valence: deg_map.get(&pt).copied().unwrap_or(2),
                is_canvas_edge: pt.0 == 0 || pt.1 == 0 || pt.0 == max_x || pt.1 == max_y,
                pinned: false,
            });
        }
    }

    let (chains, regions) = build_chains_and_regions(
        &region_loops,
        region_colors,
        &is_node,
        &node_ids,
        factor,
        to_pt,
    );

    Ok(VectorGraph {
        width: orig_w,
        height: orig_h,
        palette: palette.to_vec(),
        nodes,
        chains,
        regions,
        upscale_factor: scale,
        bg_color: None,
        is_pixel_art: true,
        adaptive_mvc_lambda: None,
        estimated_qf: None,
    })
}

fn trace_region_loops(
    adj: &BTreeMap<(usize, QPt), Vec<QPt>>,
    region_count: usize,
    max_edges: usize,
) -> Vec<Vec<Vec<QPt>>> {
    let mut region_loops = vec![Vec::new(); region_count];
    let mut visited: BTreeSet<(usize, QPt, QPt)> = BTreeSet::new();
    for (&(rid, start_a), nexts) in adj {
        for &start_b in nexts {
            if visited.contains(&(rid, start_a, start_b)) {
                continue;
            }
            let mut loop_pts = vec![start_a];
            let (mut cur_a, mut cur_b) = (start_a, start_b);
            for _ in 0..(max_edges + 4) {
                visited.insert((rid, cur_a, cur_b));
                loop_pts.push(cur_b);
                if cur_b == start_a {
                    break;
                }
                let Some(cands) = adj.get(&(rid, cur_b)) else {
                    break;
                };
                let Some(&nxt) = cands.iter().find(|&&n| !visited.contains(&(rid, cur_b, n)))
                else {
                    break;
                };
                cur_a = cur_b;
                cur_b = nxt;
            }
            if loop_pts.len() >= 4 && loop_pts.first() == loop_pts.last() {
                region_loops[rid].push(loop_pts);
            }
        }
    }
    region_loops
}

fn build_chains_and_regions(
    region_loops: &[Vec<Vec<QPt>>],
    region_colors: &[ColorRgb],
    is_node: &BTreeMap<QPt, bool>,
    node_ids: &BTreeMap<QPt, usize>,
    factor: f64,
    to_pt: impl Fn(QPt) -> Point2D<f64>,
) -> (Vec<GraphChain>, Vec<GraphRegion>) {
    let mut chain_map: BTreeMap<Vec<QPt>, usize> = BTreeMap::new();
    let mut chains: Vec<GraphChain> = Vec::new();
    let mut regions = Vec::with_capacity(region_colors.len());

    for (rid, loops) in region_loops.iter().enumerate() {
        let mut loop_refs: Vec<(f64, Vec<DirectedChainRef>)> = Vec::with_capacity(loops.len());
        for lp in loops {
            let area = signed_qpt_area(lp) * factor * factor;
            let mut refs = Vec::new();
            let n = lp.len() - 1;
            let start_idx = (0..n)
                .find(|&i| is_node.get(&lp[i]).copied().unwrap_or(false))
                .unwrap_or(0);
            let mut i = 0;
            while i < n {
                let mut seg = vec![lp[(start_idx + i) % n]];
                i += 1;
                while i < n
                    && !is_node
                        .get(&lp[(start_idx + i) % n])
                        .copied()
                        .unwrap_or(false)
                {
                    seg.push(lp[(start_idx + i) % n]);
                    i += 1;
                }
                seg.push(lp[(start_idx + i) % n]);
                let mut rev = seg.clone();
                rev.reverse();
                let dref = if let Some(&cid) = chain_map.get(&seg) {
                    DirectedChainRef {
                        chain_id: cid,
                        reversed: false,
                    }
                } else if let Some(&cid) = chain_map.get(&rev) {
                    chains[cid].right_region = Some(rid);
                    DirectedChainRef {
                        chain_id: cid,
                        reversed: true,
                    }
                } else {
                    let cid = chains.len();
                    chains.push(GraphChain {
                        id: cid,
                        start_node: node_ids[&seg[0]],
                        end_node: node_ids[&seg[seg.len() - 1]],
                        samples: seg.iter().copied().map(&to_pt).collect(),
                        left_region: Some(rid),
                        is_corner_start: true,
                        is_corner_end: true,
                        ..Default::default()
                    });
                    chain_map.insert(seg, cid);
                    DirectedChainRef {
                        chain_id: cid,
                        reversed: false,
                    }
                };
                refs.push(dref);
            }
            loop_refs.push((area, refs));
        }
        loop_refs.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        let (outer, outer_area, holes) = if let Some((fa, fr)) = loop_refs.first() {
            (
                fr.clone(),
                *fa,
                loop_refs.iter().skip(1).map(|(_, h)| h.clone()).collect(),
            )
        } else {
            (Vec::new(), 0.0, Vec::new())
        };
        regions.push(GraphRegion {
            id: rid,
            color: region_colors[rid],
            fill: FillStyle::Solid(region_colors[rid]),
            outer,
            holes,
            signed_area: outer_area,
            ..Default::default()
        });
    }
    (chains, regions)
}

fn signed_qpt_area(pts: &[QPt]) -> f64 {
    let mut sum = 0.0;
    for win in pts.windows(2) {
        let (a, b) = (win[0], win[1]);
        sum += f64::from(a.0) * f64::from(b.1) - f64::from(b.0) * f64::from(a.1);
    }
    0.5 * sum
}
