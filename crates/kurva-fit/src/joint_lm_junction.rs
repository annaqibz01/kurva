//! Joint Levenberg-Marquardt optimization of `valence >= 3` and corner `valence == 2`
//! interior junctions using exact analytical Green's Theorem coverage Jacobians.

use kurva_types::{Point2D, VectorGraph};

use crate::bezigon_energy::seg_valid;
use crate::bezigon_junction::{init_base_cov, pair_bbox_window, region_lin};
use crate::green_cov::{narrow_band_window_loss, oklab_and_dcov, OklabImage};
use crate::green_jacobian::accumulate_cubic_window_jacobian;
use crate::simvc::clamp_handle_ratio;

const MAX_WINDOW_PIXELS: usize = 256;

/// Optimize `valence >= 3` and corner `valence == 2` junctions using analytical Green Jacobians.
pub(crate) fn optimize_junctions_joint_lm(
    graph: &mut VectorGraph,
    target: &OklabImage,
    orig_nodes: &[Point2D<f64>],
) {
    let mut flat = Vec::new();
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
        if node.valence == 2
            && !incident.iter().any(|&(ci, st)| {
                let c = &graph.chains[ci];
                (st && c.is_corner_start) || (!st && c.is_corner_end)
            })
        {
            continue;
        }
        let orig_pos = orig_nodes.get(n_idx).copied().unwrap_or(node.pos);
        let mut h = [[0.0_f64; 2]; 2];
        let mut g = [0.0_f64; 2];
        let mut cur_e = 0.0;

        for &(ci, is_start) in &incident {
            let ch = &graph.chains[ci];
            let seg = if is_start {
                ch.segments[0]
            } else {
                *ch.segments.last().unwrap_or(&ch.segments[0])
            };
            let Some((ll, rl)) =
                region_lin(graph, ch.left_region).zip(region_lin(graph, ch.right_region))
            else {
                continue;
            };
            let Some((x0, y0, win_w, win_h)) = pair_bbox_window(seg, seg, target) else {
                continue;
            };
            let wn = win_w * win_h;
            if wn == 0 || wn > MAX_WINDOW_PIXELS {
                continue;
            }
            let base = init_base_cov(&[seg], x0, y0, win_w, win_h, &mut flat);
            let mut cov = vec![0.0_f64; wn];
            let mut dcov = vec![[0.0_f64; 8]; wn];
            accumulate_cubic_window_jacobian(&seg, 1.0, x0, y0, win_w, win_h, &mut cov, &mut dcov);
            let k_off = if is_start { 0 } else { 6 };
            for wy in 0..win_h {
                for wx in 0..win_w {
                    let idx = wy * win_w + wx;
                    let (pred, dlab) = oklab_and_dcov(base[idx], ll, rl);
                    let tgt = target.target_lab[(y0 + wy) * target.width + (x0 + wx)];
                    let res = [pred[0] - tgt[0], pred[1] - tgt[1], pred[2] - tgt[2]];
                    cur_e += res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
                    let (jx, jy) = (-dcov[idx][k_off], -dcov[idx][k_off + 1]);
                    for c in 0..3 {
                        let (ax, ay) = (dlab[c] * jx, dlab[c] * jy);
                        h[0][0] += ax * ax;
                        h[0][1] += ax * ay;
                        h[1][0] += ay * ax;
                        h[1][1] += ay * ay;
                        g[0] += ax * res[c];
                        g[1] += ay * res[c];
                    }
                }
            }
        }
        let d0 = h[0][0] + 1.0e-2 * (h[0][0] + 1.0e-5);
        let d1 = h[1][1] + 1.0e-2 * (h[1][1] + 1.0e-5);
        let det = d0 * d1 - h[0][1] * h[1][0];
        if det.abs() <= 1.0e-12 {
            continue;
        }
        let dx = -(d1 * g[0] - h[0][1] * g[1]) / det;
        let dy = -(-h[1][0] * g[0] + d0 * g[1]) / det;
        let cand = Point2D::new(
            node.pos.x + dx.clamp(-0.25, 0.25),
            node.pos.y + dy.clamp(-0.25, 0.25),
        );
        if cand.distance(orig_pos) > 0.40 || !cand.x.is_finite() || !cand.y.is_finite() {
            continue;
        }
        let mut new_e = 0.0;
        let mut valid = true;
        for &(ci, is_start) in &incident {
            let ch = &graph.chains[ci];
            let old = if is_start {
                ch.segments[0]
            } else {
                *ch.segments.last().unwrap_or(&ch.segments[0])
            };
            let mut seg = old;
            if is_start {
                seg.p0 = cand;
            } else {
                seg.p3 = cand;
            }
            clamp_handle_ratio(&mut seg);
            if !seg_valid(&seg) {
                valid = false;
                break;
            }
            if let (Some(ll), Some(rl)) = (
                region_lin(graph, ch.left_region),
                region_lin(graph, ch.right_region),
            ) {
                if let Some((x0, y0, win_w, win_h)) = pair_bbox_window(seg, seg, target) {
                    let base = init_base_cov(&[seg], x0, y0, win_w, win_h, &mut flat);
                    new_e += narrow_band_window_loss(
                        &[old],
                        &[seg],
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
            }
        }
        if valid && new_e < cur_e - 1.0e-4 {
            graph.nodes[n_idx].pos = cand;
            for &(ci, is_start) in &incident {
                let ch = &mut graph.chains[ci];
                if is_start {
                    ch.segments[0].p0 = cand;
                    clamp_handle_ratio(&mut ch.segments[0]);
                    if let Some(s) = ch.samples.first_mut() {
                        *s = cand;
                    }
                } else {
                    if let Some(seg) = ch.segments.last_mut() {
                        seg.p3 = cand;
                        clamp_handle_ratio(seg);
                    }
                    if let Some(s) = ch.samples.last_mut() {
                        *s = cand;
                    }
                }
            }
        }
    }
}
