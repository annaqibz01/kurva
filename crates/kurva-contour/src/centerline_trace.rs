//! Frame-field-guided chain tracing and X-junction pairing for skeleton graphs.

use crate::error::ContourError;
use kurva_types::{ColorRgb, GraphChain, GraphNode, Point2D, VectorGraph};
use std::collections::{BTreeMap, BTreeSet};

const OFFSETS: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

pub(crate) fn trace_skeleton_to_graph(
    skel: &[u8],
    half_widths: &[f64],
    tangents: &[(f64, f64)],
    w: usize,
    h: usize,
    ink_color: ColorRgb,
    bg_color: Option<ColorRgb>,
) -> Result<VectorGraph, ContourError> {
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel[idx] == 0 {
                continue;
            }
            let mut nbrs = Vec::new();
            for (dx, dy) in OFFSETS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                    let nidx = ny as usize * w + nx as usize;
                    if skel[nidx] != 0 {
                        nbrs.push(nidx);
                    }
                }
            }
            adj.insert(idx, nbrs);
        }
    }

    let mut is_node: BTreeSet<usize> = adj
        .iter()
        .filter(|(_, nbrs)| nbrs.len() != 2)
        .map(|(&idx, _)| idx)
        .collect();

    let mut visited_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut raw_chains: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let max_steps = skel.len() + 4;

    let node_list: Vec<usize> = is_node.iter().copied().collect();
    for start in node_list {
        let Some(nbrs) = adj.get(&start) else {
            continue;
        };
        for &next in nbrs {
            if visited_edges.contains(&(start, next)) {
                continue;
            }
            let (end, pts) =
                trace_branch(start, next, &adj, &is_node, &mut visited_edges, max_steps);
            raw_chains.push((start, end, pts));
        }
    }

    let all_skel: Vec<usize> = adj.keys().copied().collect();
    for start in all_skel {
        let Some(nbrs) = adj.get(&start) else {
            continue;
        };
        for &next in nbrs {
            if visited_edges.contains(&(start, next)) {
                continue;
            }
            is_node.insert(start);
            let (end, pts) =
                trace_branch(start, next, &adj, &is_node, &mut visited_edges, max_steps);
            raw_chains.push((start, end, pts));
        }
    }

    let merged = merge_x_junctions(raw_chains, tangents, w);
    build_vector_graph(merged, half_widths, w, h, ink_color, bg_color)
}

fn trace_branch(
    start: usize,
    first_next: usize,
    adj: &BTreeMap<usize, Vec<usize>>,
    is_node: &BTreeSet<usize>,
    visited: &mut BTreeSet<(usize, usize)>,
    max_steps: usize,
) -> (usize, Vec<usize>) {
    let mut pts = vec![start, first_next];
    visited.insert((start, first_next));
    visited.insert((first_next, start));
    let mut prev = start;
    let mut cur = first_next;
    for _ in 0..max_steps {
        if is_node.contains(&cur) {
            break;
        }
        let next = adj
            .get(&cur)
            .and_then(|nbrs| nbrs.iter().copied().find(|&n| n != prev));
        match next {
            Some(n) => {
                visited.insert((cur, n));
                visited.insert((n, cur));
                pts.push(n);
                prev = cur;
                cur = n;
            }
            None => break,
        }
    }
    (cur, pts)
}

fn branch_tangent(pts: &[usize], at_start: bool, w: usize) -> (f64, f64) {
    let (a, b) = if at_start {
        (pts[0], pts[pts.len().min(4) - 1])
    } else {
        (pts[pts.len().saturating_sub(4)], pts[pts.len() - 1])
    };
    let dx = (b % w) as f64 - (a % w) as f64;
    let dy = (b / w) as f64 - (a / w) as f64;
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1.0e-9 {
        (dx / len, dy / len)
    } else {
        (1.0, 0.0)
    }
}

fn merge_x_junctions(
    mut chains: Vec<(usize, usize, Vec<usize>)>,
    tangents: &[(f64, f64)],
    w: usize,
) -> Vec<(usize, usize, Vec<usize>)> {
    let mut i = 0;
    while i < chains.len() {
        let junc = chains[i].1;
        if chains[i].0 == junc {
            i += 1;
            continue;
        }
        let t_in = branch_tangent(&chains[i].2, false, w);
        let ft = tangents[junc];
        let mut best_idx = None;
        let mut best_flip = false;
        let mut best_dot = 0.72_f64;

        for (j, ch) in chains.iter().enumerate().skip(i + 1) {
            if ch.0 == junc && ch.1 != junc {
                let t_out = branch_tangent(&ch.2, true, w);
                let dot = t_in.0 * t_out.0 + t_in.1 * t_out.1;
                let frame_align = (t_out.0 * ft.0 + t_out.1 * ft.1).abs();
                if dot > best_dot && frame_align > 0.35 {
                    best_dot = dot;
                    best_idx = Some(j);
                    best_flip = false;
                }
            } else if ch.1 == junc && ch.0 != junc {
                let t_rev = branch_tangent(&ch.2, false, w);
                let dot = -(t_in.0 * t_rev.0 + t_in.1 * t_rev.1);
                let frame_align = (t_rev.0 * ft.0 + t_rev.1 * ft.1).abs();
                if dot > best_dot && frame_align > 0.35 {
                    best_dot = dot;
                    best_idx = Some(j);
                    best_flip = true;
                }
            }
        }
        if let Some(j) = best_idx {
            let mut next_ch = chains.remove(j);
            if best_flip {
                next_ch.2.reverse();
                std::mem::swap(&mut next_ch.0, &mut next_ch.1);
            }
            chains[i].2.extend_from_slice(&next_ch.2[1..]);
            chains[i].1 = next_ch.1;
            continue;
        }
        i += 1;
    }
    chains
}

fn build_vector_graph(
    chains_raw: Vec<(usize, usize, Vec<usize>)>,
    half_widths: &[f64],
    w: usize,
    h: usize,
    ink_color: ColorRgb,
    bg_color: Option<ColorRgb>,
) -> Result<VectorGraph, ContourError> {
    let mut node_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes = Vec::new();
    let mut get_node = |pix: usize| -> usize {
        if let Some(&id) = node_map.get(&pix) {
            return id;
        }
        let id = nodes.len();
        node_map.insert(pix, id);
        nodes.push(GraphNode {
            id,
            pos: Point2D::new((pix % w) as f64 + 0.5, (pix / w) as f64 + 0.5),
            valence: 1,
            is_canvas_edge: false,
            pinned: false,
        });
        id
    };

    let mut chains = Vec::with_capacity(chains_raw.len());
    for (s_pix, e_pix, pts) in chains_raw {
        if pts.len() < 2 {
            continue;
        }
        let s_id = get_node(s_pix);
        let e_id = get_node(e_pix);
        let mut widths: Vec<f64> = pts
            .iter()
            .map(|&p| (half_widths[p] * 2.0).max(1.0))
            .collect();
        widths.sort_by(f64::total_cmp);
        let sw = widths[widths.len() / 2];
        let samples = pts
            .iter()
            .map(|&p| Point2D::new((p % w) as f64 + 0.5, (p / w) as f64 + 0.5))
            .collect();
        let cid = chains.len();
        chains.push(GraphChain {
            id: cid,
            start_node: s_id,
            end_node: e_id,
            samples,
            stroke_width: Some(sw),
            ..Default::default()
        });
    }

    let mut palette = Vec::new();
    if let Some(bg) = bg_color {
        palette.push(bg);
    }
    palette.push(ink_color);

    Ok(VectorGraph {
        width: w,
        height: h,
        palette,
        nodes,
        chains,
        regions: Vec::new(),
        upscale_factor: 1,
        bg_color,
        is_pixel_art: false,
        adaptive_mvc_lambda: None,
        estimated_qf: None,
    })
}

#[cfg(test)]
mod tests {
    use crate::centerline::extract_centerline_vector_graph;
    use kurva_types::ColorRgb;

    #[test]
    fn x_junction_traces_through_without_double_walls() {
        let (w, h) = (32, 32);
        let mut mask = vec![0_u8; w * h];
        for i in 4..28 {
            mask[i * w + i] = 1;
            mask[i * w + (31 - i)] = 1;
        }
        let ink = ColorRgb::new(20, 20, 20);
        let bg = Some(ColorRgb::new(240, 240, 240));
        let g1 = extract_centerline_vector_graph(&mask, w, h, ink, bg).unwrap();
        let g2 = extract_centerline_vector_graph(&mask, w, h, ink, bg).unwrap();
        assert_eq!(g1, g2);
        assert!(g1.validate_watertightness().is_ok());
        assert!(!g1.chains.is_empty());
        assert!(g1.chains.iter().all(|c| c.stroke_width.is_some()));
        assert!(g1
            .nodes
            .iter()
            .all(|n| n.pos.x.is_finite() && n.pos.y.is_finite()));
    }
}
