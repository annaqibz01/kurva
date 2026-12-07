//! Deterministic region stacking and cutout hole generation.

use kurva_types::{
    reverse_bezier, BezierSegment, DirectedChainRef, GraphChain, Point2D, StackingMode, VectorGraph,
};

/// Resolve [`StackingMode::Auto`] into a concrete stacking strategy.
pub fn resolve_stacking_mode(_graph: &VectorGraph, mode: StackingMode) -> StackingMode {
    match mode {
        StackingMode::Auto => StackingMode::Stacked,
        other => other,
    }
}

/// Compute `(region_index, nesting_depth)` sorted by depth ascending, area descending, id ascending.
pub fn ordered_regions(graph: &VectorGraph) -> Vec<(usize, usize)> {
    let n = graph.regions.len();
    let mut out = Vec::with_capacity(n);
    for (idx, _) in graph.regions.iter().enumerate() {
        let depth = region_depth(graph, idx);
        out.push((idx, depth));
    }
    out.sort_by(|&(ia, da), &(ib, db)| {
        da.cmp(&db)
            .then_with(|| {
                graph.regions[ib]
                    .signed_area
                    .abs()
                    .total_cmp(&graph.regions[ia].signed_area.abs())
            })
            .then_with(|| graph.regions[ia].id.cmp(&graph.regions[ib].id))
    });
    out
}

fn region_depth(graph: &VectorGraph, start_idx: usize) -> usize {
    let mut depth = 0usize;
    let mut cur = graph.regions[start_idx].parent_region;
    let cap = graph.regions.len();
    while let Some(parent_id) = cur {
        if depth >= cap {
            break;
        }
        depth += 1;
        cur = graph
            .regions
            .iter()
            .find(|r| r.id == parent_id)
            .and_then(|r| r.parent_region);
    }
    depth
}

/// Collect directed chain loops for `region_idx`, adding opposite-wound child cutouts in `Cutout` mode.
pub fn region_loops(
    graph: &VectorGraph,
    region_idx: usize,
    mode: StackingMode,
) -> Vec<Vec<BezierSegment>> {
    let region = &graph.regions[region_idx];
    let mut loops = Vec::new();
    let outer = chain_refs_to_segments(graph, &region.outer);
    if outer.is_empty() {
        return loops;
    }
    let outer_sign = loop_signed_area(&outer);
    loops.push(outer);

    for hole in &region.holes {
        let hole_segs = chain_refs_to_segments(graph, hole);
        if !hole_segs.is_empty() {
            loops.push(ensure_opposite_winding(hole_segs, outer_sign));
        }
    }

    if mode == StackingMode::Cutout {
        let mut children: Vec<usize> = graph
            .regions
            .iter()
            .enumerate()
            .filter(|&(_, r)| r.parent_region == Some(region.id))
            .map(|(idx, _)| idx)
            .collect();
        children.sort_by_key(|&idx| graph.regions[idx].id);
        for child_idx in children {
            let child_outer = chain_refs_to_segments(graph, &graph.regions[child_idx].outer);
            if !child_outer.is_empty() {
                loops.push(ensure_opposite_winding(child_outer, outer_sign));
            }
        }
    }
    loops
}

/// Convert a directed chain loop into contiguous [`BezierSegment`]s.
pub fn chain_refs_to_segments(
    graph: &VectorGraph,
    refs: &[DirectedChainRef],
) -> Vec<BezierSegment> {
    let mut segs = Vec::new();
    for cref in refs {
        let Some(chain) = graph.chains.iter().find(|c| c.id == cref.chain_id) else {
            continue;
        };
        append_chain_segments(chain, cref.reversed, &mut segs);
    }
    segs
}

fn append_chain_segments(chain: &GraphChain, reversed: bool, out: &mut Vec<BezierSegment>) {
    if !chain.segments.is_empty() {
        if reversed {
            for seg in chain.segments.iter().rev() {
                out.push(reverse_bezier(*seg));
            }
        } else {
            out.extend_from_slice(&chain.segments);
        }
        return;
    }
    if chain.samples.len() >= 2 {
        let pts: Vec<Point2D<f64>> = if reversed {
            chain.samples.iter().copied().rev().collect()
        } else {
            chain.samples.clone()
        };
        for pair in pts.windows(2) {
            out.push(BezierSegment {
                p0: pair[0],
                p1: pair[0],
                p2: pair[1],
                p3: pair[1],
            });
        }
    }
}

fn ensure_opposite_winding(
    mut segs: Vec<BezierSegment>,
    reference_area: f64,
) -> Vec<BezierSegment> {
    let area = loop_signed_area(&segs);
    if (area >= 0.0) == (reference_area >= 0.0) {
        segs = segs.into_iter().rev().map(reverse_bezier).collect();
    }
    segs
}

/// Approximate signed area of a closed Bezier loop via endpoint shoelace sum.
pub fn loop_signed_area(segs: &[BezierSegment]) -> f64 {
    let mut sum = 0.0;
    for s in segs {
        sum += s.p0.x * s.p3.y - s.p3.x * s.p0.y;
    }
    0.5 * sum
}
