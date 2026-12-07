//! Region Supporting Tree (Du et al.) back-to-front layer ordering over the RAG.

use std::collections::BinaryHeap;
use std::f64::consts::PI;

use kurva_types::{Point2D, VectorGraph};

const T_JUNCTION_TOL_RAD: f64 = 15.0 * PI / 180.0;

/// Compute back-to-front region indices using containment, T-junction occlusion cues,
/// and figure-ground area ratios over the Region Adjacency Graph.
pub fn ordered_regions_supporting_tree(graph: &VectorGraph) -> Vec<usize> {
    let n = graph.regions.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let areas: Vec<f64> = graph.regions.iter().map(|r| r.signed_area.abs()).collect();
    let bboxes: Vec<(f64, f64, f64, f64)> = (0..n).map(|i| region_bbox(graph, i)).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0_usize; n];

    // 1. Explicit parent_region & geometric containment edges (parent -> child).
    for c in 0..n {
        if let Some(pid) = graph.regions[c].parent_region {
            if let Some(p) = graph.regions.iter().position(|r| r.id == pid) {
                add_edge(p, c, &mut adj, &mut indeg);
            }
        }
        for p in 0..n {
            if p != c && areas[p] > areas[c] * 1.15 && bbox_contains(bboxes[p], bboxes[c]) {
                add_edge(p, c, &mut adj, &mut indeg);
            }
        }
    }

    // 2. T-junction occlusion cues at valence >= 3 nodes.
    add_tjunction_occlusion_edges(graph, &mut adj, &mut indeg);

    // 3. RAG adjacency figure-ground area ratio fallback (larger -> smaller).
    for ch in &graph.chains {
        if let (Some(l_id), Some(r_id)) = (ch.left_region, ch.right_region) {
            if let (Some(li), Some(ri)) = (
                graph.regions.iter().position(|r| r.id == l_id),
                graph.regions.iter().position(|r| r.id == r_id),
            ) {
                if li != ri && !has_edge(&adj, li, ri) && !has_edge(&adj, ri, li) {
                    if areas[li] >= areas[ri] {
                        add_edge(li, ri, &mut adj, &mut indeg);
                    } else {
                        add_edge(ri, li, &mut adj, &mut indeg);
                    }
                }
            }
        }
    }

    // 4. Topological sort breaking any remaining cycles by largest area first.
    topo_sort_area_tiebreak(graph, &areas, &adj, &mut indeg)
}

fn add_tjunction_occlusion_edges(graph: &VectorGraph, adj: &mut [Vec<usize>], indeg: &mut [usize]) {
    for node in &graph.nodes {
        if node.valence < 3 {
            continue;
        }
        let mut inc: Vec<(usize, Point2D<f64>)> = Vec::new();
        for (ci, ch) in graph.chains.iter().enumerate() {
            if ch.start_node == node.id {
                if let Some(dir) = chain_dir(ch, true) {
                    inc.push((ci, dir));
                }
            } else if ch.end_node == node.id {
                if let Some(dir) = chain_dir(ch, false) {
                    inc.push((ci, dir));
                }
            }
        }
        for i in 0..inc.len() {
            for j in (i + 1)..inc.len() {
                let (ci, di) = inc[i];
                let (cj, dj) = inc[j];
                let cos_t = (di.x * dj.x + di.y * dj.y).clamp(-1.0, 1.0);
                if (PI - cos_t.acos()).abs() > T_JUNCTION_TOL_RAD {
                    continue;
                }
                // Regions sharing the collinear top of the T occlude stem-adjacent regions.
                let top_regs = [graph.chains[ci].left_region, graph.chains[ci].right_region];
                let stem_regs = inc
                    .iter()
                    .filter(|&&(ck, _)| ck != ci && ck != cj)
                    .flat_map(|&(ck, _)| {
                        [graph.chains[ck].left_region, graph.chains[ck].right_region]
                    });
                for s_id in stem_regs.flatten() {
                    if top_regs.contains(&Some(s_id)) {
                        continue;
                    }
                    let Some(si) = graph.regions.iter().position(|r| r.id == s_id) else {
                        continue;
                    };
                    for t_id in top_regs.into_iter().flatten() {
                        if let Some(ti) = graph.regions.iter().position(|r| r.id == t_id) {
                            if si != ti {
                                add_edge(si, ti, adj, indeg);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn topo_sort_area_tiebreak(
    graph: &VectorGraph,
    areas: &[f64],
    adj: &[Vec<usize>],
    indeg: &mut [usize],
) -> Vec<usize> {
    let n = graph.regions.len();
    let mut visited = vec![false; n];
    let mut out = Vec::with_capacity(n);
    let mut heap: BinaryHeap<(u64, std::cmp::Reverse<usize>, usize)> = BinaryHeap::new();

    for i in 0..n {
        if indeg[i] == 0 {
            heap.push((
                areas[i].to_bits(),
                std::cmp::Reverse(graph.regions[i].id),
                i,
            ));
        }
    }

    while out.len() < n {
        let u = if let Some((_, _, idx)) = heap.pop() {
            idx
        } else {
            // Break cycle by picking the unvisited region with largest area.
            let Some(best) = (0..n)
                .filter(|&i| !visited[i])
                .max_by(|&a, &b| areas[a].total_cmp(&areas[b]))
            else {
                break;
            };
            best
        };
        if visited[u] {
            continue;
        }
        visited[u] = true;
        out.push(u);
        for &v in &adj[u] {
            if !visited[v] {
                indeg[v] = indeg[v].saturating_sub(1);
                if indeg[v] == 0 {
                    heap.push((
                        areas[v].to_bits(),
                        std::cmp::Reverse(graph.regions[v].id),
                        v,
                    ));
                }
            }
        }
    }
    out
}

fn chain_dir(ch: &kurva_types::GraphChain, at_start: bool) -> Option<Point2D<f64>> {
    let (a, b) = if !ch.segments.is_empty() {
        if at_start {
            (ch.segments[0].p0, ch.segments[0].p3)
        } else {
            let s = ch.segments[ch.segments.len() - 1];
            (s.p3, s.p0)
        }
    } else if ch.samples.len() >= 2 {
        if at_start {
            (ch.samples[0], ch.samples[1])
        } else {
            (
                ch.samples[ch.samples.len() - 1],
                ch.samples[ch.samples.len() - 2],
            )
        }
    } else {
        return None;
    };
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len = dx.hypot(dy);
    (len > 1.0e-6).then_some(Point2D::new(dx / len, dy / len))
}

fn region_bbox(graph: &VectorGraph, r_idx: usize) -> (f64, f64, f64, f64) {
    let (mut x0, mut y0, mut x1, mut y1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for cref in &graph.regions[r_idx].outer {
        if let Some(ch) = graph.chains.iter().find(|c| c.id == cref.chain_id) {
            for p in &ch.samples {
                x0 = x0.min(p.x);
                y0 = y0.min(p.y);
                x1 = x1.max(p.x);
                y1 = y1.max(p.y);
            }
        }
    }
    (x0, y0, x1, y1)
}

fn bbox_contains(outer: (f64, f64, f64, f64), inner: (f64, f64, f64, f64)) -> bool {
    outer.0 <= inner.0 + 0.5
        && outer.1 <= inner.1 + 0.5
        && outer.2 + 0.5 >= inner.2
        && outer.3 + 0.5 >= inner.3
}

fn has_edge(adj: &[Vec<usize>], u: usize, v: usize) -> bool {
    adj[u].contains(&v)
}

fn add_edge(u: usize, v: usize, adj: &mut [Vec<usize>], indeg: &mut [usize]) {
    if u != v && !adj[u].contains(&v) {
        adj[u].push(v);
        indeg[v] += 1;
    }
}
