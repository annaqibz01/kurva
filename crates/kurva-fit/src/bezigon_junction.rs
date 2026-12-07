//! Joint subpixel optimization of `valence >= 3` interior [`GraphNode`] junctions.

use kurva_types::{BezierSegment, Point2D, VectorGraph};

use crate::bezigon_energy::seg_valid;
use crate::green_clip::flatten_cubic;
use crate::green_cov::{narrow_band_window_loss, rgb_to_linear, OklabImage};

#[allow(dead_code)]
const FD_EPS: f64 = 0.02;
#[allow(dead_code)]
const MAX_STEP_SHIFT: f64 = 0.25;

#[allow(dead_code)]
pub(crate) fn optimize_junctions(
    graph: &mut VectorGraph,
    target: &OklabImage,
    orig_nodes: &[Point2D<f64>],
) {
    for n_idx in 0..graph.nodes.len() {
        let node = graph.nodes[n_idx];
        if node.pinned || node.is_canvas_edge || node.valence < 2 {
            continue;
        }
        let incident: Vec<(usize, bool)> = graph
            .chains
            .iter()
            .enumerate()
            .filter_map(|(ci, c)| {
                if c.segments.is_empty() {
                    return None;
                }
                if c.start_node == n_idx {
                    Some((ci, true))
                } else if c.end_node == n_idx {
                    Some((ci, false))
                } else {
                    None
                }
            })
            .collect();
        if incident.is_empty() {
            continue;
        }
        if node.valence == 2 {
            let is_corner = incident.iter().any(|&(ci, is_start)| {
                let c = &graph.chains[ci];
                (is_start && c.is_corner_start) || (!is_start && c.is_corner_end)
            });
            if !is_corner {
                continue;
            }
        }
        let orig_pos = orig_nodes.get(n_idx).copied().unwrap_or(node.pos);

        let eval_pos = |pos: Point2D<f64>| -> Option<f64> {
            let mut total = 0.0;
            let mut flat = Vec::new();
            for &(ci, is_start) in &incident {
                let ch = &graph.chains[ci];
                let old_seg = if is_start {
                    ch.segments[0]
                } else {
                    *ch.segments.last()?
                };
                let mut new_seg = old_seg;
                if is_start {
                    new_seg.p0 = pos;
                } else {
                    new_seg.p3 = pos;
                }
                if !seg_valid(&new_seg) {
                    return None;
                }
                let (Some(ll), Some(rl)) = (
                    region_lin(graph, ch.left_region),
                    region_lin(graph, ch.right_region),
                ) else {
                    continue;
                };
                let Some((x0, y0, win_w, win_h)) = pair_bbox_window(old_seg, new_seg, target)
                else {
                    continue;
                };
                let base = init_base_cov(&[old_seg], x0, y0, win_w, win_h, &mut flat);
                total += narrow_band_window_loss(
                    &[old_seg],
                    &[new_seg],
                    ll,
                    rl,
                    &base,
                    x0,
                    y0,
                    win_w,
                    win_h,
                    target,
                );
            }
            total.is_finite().then_some(total)
        };

        let Some(cur_e) = eval_pos(node.pos) else {
            continue;
        };
        let gx = match (
            eval_pos(Point2D::new(node.pos.x + FD_EPS, node.pos.y)),
            eval_pos(Point2D::new(node.pos.x - FD_EPS, node.pos.y)),
        ) {
            (Some(ep), Some(em)) => (ep - em) / (2.0 * FD_EPS),
            _ => 0.0,
        };
        let gy = match (
            eval_pos(Point2D::new(node.pos.x, node.pos.y + FD_EPS)),
            eval_pos(Point2D::new(node.pos.x, node.pos.y - FD_EPS)),
        ) {
            (Some(ep), Some(em)) => (ep - em) / (2.0 * FD_EPS),
            _ => 0.0,
        };
        let g_norm = gx.hypot(gy);
        if !g_norm.is_finite() || g_norm <= 1.0e-6 {
            continue;
        }
        let mut alpha = (MAX_STEP_SHIFT / g_norm.max(1.0)).min(0.40 / g_norm.max(1.0));
        for _ in 0..4 {
            let cand = Point2D::new(node.pos.x - alpha * gx, node.pos.y - alpha * gy);
            if cand.distance(orig_pos) <= 0.40 {
                if let Some(te) = eval_pos(cand) {
                    if te < cur_e - 1.0e-4 {
                        graph.nodes[n_idx].pos = cand;
                        for &(ci, is_start) in &incident {
                            let ch = &mut graph.chains[ci];
                            if is_start {
                                ch.segments[0].p0 = cand;
                                if let Some(s) = ch.samples.first_mut() {
                                    *s = cand;
                                }
                            } else {
                                if let Some(seg) = ch.segments.last_mut() {
                                    seg.p3 = cand;
                                }
                                if let Some(s) = ch.samples.last_mut() {
                                    *s = cand;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            alpha *= 0.4;
        }
    }
}

pub(crate) fn region_lin(graph: &VectorGraph, reg_id: Option<usize>) -> Option<[f64; 3]> {
    graph.regions.get(reg_id?).map(|r| rgb_to_linear(r.color))
}

pub(crate) fn pair_bbox_window(
    a: BezierSegment,
    b: BezierSegment,
    target: &OklabImage,
) -> Option<(usize, usize, usize, usize)> {
    let pts = [a.p0, a.p1, a.p2, a.p3, b.p0, b.p1, b.p2, b.p3];
    let min_x = pts.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
    let min_y = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let max_y = pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
    let x0 = ((min_x - 1.0).floor().max(0.0) as usize).min(target.width);
    let y0 = ((min_y - 1.0).floor().max(0.0) as usize).min(target.height);
    let x1 = ((max_x + 2.0).ceil().max(0.0) as usize).min(target.width);
    let y1 = ((max_y + 2.0).ceil().max(0.0) as usize).min(target.height);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

pub(crate) fn init_base_cov(
    segs: &[BezierSegment],
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    flat: &mut Vec<(Point2D<f64>, Point2D<f64>)>,
) -> Vec<f64> {
    flat.clear();
    for seg in segs {
        flatten_cubic(seg, flat);
    }
    let mut cov = vec![0.5_f64; win_w * win_h];
    if flat.is_empty() {
        return cov;
    }
    for wy in 0..win_h {
        let cy = (y0 + wy) as f64 + 0.5;
        for wx in 0..win_w {
            let cx = (x0 + wx) as f64 + 0.5;
            let p = Point2D::new(cx, cy);
            let mut best_d2 = f64::INFINITY;
            let mut left_side = false;
            for &(a, b) in flat.iter() {
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                let l2 = dx * dx + dy * dy;
                if l2 <= 1.0e-18 {
                    continue;
                }
                let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / l2).clamp(0.0, 1.0);
                let proj = Point2D::new(a.x + t * dx, a.y + t * dy);
                let d2 = p.distance_squared(proj);
                if d2 < best_d2 {
                    best_d2 = d2;
                    let cross = dx * (p.y - a.y) - dy * (p.x - a.x);
                    let seg_len = l2.sqrt();
                    let sd = cross / seg_len;
                    left_side = sd >= 0.0;
                    if d2 <= 0.75 * 0.75 {
                        // Exact linear-box coverage approximation for subpixel boundary cells.
                        let nx = (dy / seg_len).abs();
                        let ny = (dx / seg_len).abs();
                        let span = nx.max(ny).max(1.0e-6);
                        cov[wy * win_w + wx] = (0.5 + sd / span).clamp(0.0, 1.0);
                    } else {
                        cov[wy * win_w + wx] = if left_side { 1.0 } else { 0.0 };
                    }
                }
            }
            let _ = left_side;
        }
    }
    cov
}
