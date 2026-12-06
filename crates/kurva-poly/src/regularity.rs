//! Global geometric regularity and symmetry solver for [`VectorGraph`].
//!
//! Enforces a strict hard displacement cap (`<= 0.35` px) on every node and
//! sample while snapping axial/diagonal runs, unifying collinear segments,
//! aligning concentric arc centers, and enforcing repeated-shape symmetry.

use kurva_types::{Point2D, VectorGraph};

use crate::regularity_collinear::unify_collinear_runs;
use crate::regularity_sym::{align_concentric_centers, enforce_symmetry_and_repetition};

#[allow(dead_code)]
pub(crate) const MAX_REGULARITY_SHIFT: f64 = 0.35;
const SAFE_SHIFT_CAP: f64 = 0.349_999;
const AXIAL_TOL_DEG: f64 = 1.5;
const RIGHT_ANGLE_MIN_DEG: f64 = 88.0;
const RIGHT_ANGLE_MAX_DEG: f64 = 92.0;
const EPS: f64 = 1.0e-9;

/// Run all deterministic regularity passes on `graph` with a strict `<= 0.35` px
/// displacement cap per node and sample.
pub(crate) fn apply_global_regularity(graph: &mut VectorGraph) {
    let orig_nodes: Vec<Point2D<f64>> = graph.nodes.iter().map(|n| n.pos).collect();
    let orig_samples: Vec<Vec<Point2D<f64>>> =
        graph.chains.iter().map(|c| c.samples.clone()).collect();

    snap_axial_and_right_angles(graph);
    unify_collinear_runs(graph);
    align_concentric_centers(graph);
    enforce_symmetry_and_repetition(graph);

    enforce_shift_cap_and_sync(graph, &orig_nodes, &orig_samples);
}

fn snap_axial_and_right_angles(graph: &mut VectorGraph) {
    for c_idx in 0..graph.chains.len() {
        let s_node = graph.chains[c_idx].start_node;
        let e_node = graph.chains[c_idx].end_node;
        let n = graph.chains[c_idx].samples.len();
        if n < 2 {
            continue;
        }
        for k in 0..(n - 1) {
            let a = graph.chains[c_idx].samples[k];
            let b = graph.chains[c_idx].samples[k + 1];
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1.5 {
                continue;
            }
            let angle_deg = dy.atan2(dx).to_degrees();
            let nearest_45 = (angle_deg / 45.0).round() * 45.0;
            if (angle_deg - nearest_45).abs() <= AXIAL_TOL_DEG {
                let target_rad = nearest_45.to_radians();
                let mid = Point2D::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
                let half = 0.5 * len;
                let na = Point2D::new(
                    mid.x - half * target_rad.cos(),
                    mid.y - half * target_rad.sin(),
                );
                let nb = Point2D::new(
                    mid.x + half * target_rad.cos(),
                    mid.y + half * target_rad.sin(),
                );
                apply_segment_snap(graph, c_idx, k, s_node, e_node, n, na, nb);
            }
        }
        for k in 1..(n - 1) {
            let a = graph.chains[c_idx].samples[k - 1];
            let b = graph.chains[c_idx].samples[k];
            let c = graph.chains[c_idx].samples[k + 1];
            let (ux, uy) = (a.x - b.x, a.y - b.y);
            let (vx, vy) = (c.x - b.x, c.y - b.y);
            let lu = (ux * ux + uy * uy).sqrt();
            let lv = (vx * vx + vy * vy).sqrt();
            if lu < 1.5 || lv < 1.5 {
                continue;
            }
            let deg = ((ux * vx + uy * vy) / (lu * lv))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            if (RIGHT_ANGLE_MIN_DEG..=RIGHT_ANGLE_MAX_DEG).contains(&deg) {
                let mid = Point2D::new(0.5 * (a.x + c.x), 0.5 * (a.y + c.y));
                let rad = 0.5 * a.distance_squared(c).sqrt();
                let (dir_x, dir_y) = (b.x - mid.x, b.y - mid.y);
                let d_len = (dir_x * dir_x + dir_y * dir_y).sqrt();
                if d_len > EPS {
                    let snapped =
                        Point2D::new(mid.x + dir_x / d_len * rad, mid.y + dir_y / d_len * rad);
                    if snapped.x.is_finite() && snapped.y.is_finite() {
                        graph.chains[c_idx].samples[k] = snapped;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_segment_snap(
    graph: &mut VectorGraph,
    c_idx: usize,
    k: usize,
    s_node: usize,
    e_node: usize,
    n: usize,
    na: Point2D<f64>,
    nb: Point2D<f64>,
) {
    if !na.x.is_finite() || !na.y.is_finite() || !nb.x.is_finite() || !nb.y.is_finite() {
        return;
    }
    if k == 0 {
        if !graph.nodes[s_node].pinned {
            graph.nodes[s_node].pos = na;
            graph.chains[c_idx].samples[0] = na;
        }
    } else {
        graph.chains[c_idx].samples[k] = na;
    }
    if k + 1 == n - 1 {
        if !graph.nodes[e_node].pinned {
            graph.nodes[e_node].pos = nb;
            graph.chains[c_idx].samples[n - 1] = nb;
        }
    } else {
        graph.chains[c_idx].samples[k + 1] = nb;
    }
}

fn enforce_shift_cap_and_sync(
    graph: &mut VectorGraph,
    orig_nodes: &[Point2D<f64>],
    orig_samples: &[Vec<Point2D<f64>>],
) {
    for (node, &orig) in graph.nodes.iter_mut().zip(orig_nodes.iter()) {
        if node.pinned || !node.pos.x.is_finite() || !node.pos.y.is_finite() {
            node.pos = orig;
            continue;
        }
        node.pos = clamp_shift(orig, node.pos, SAFE_SHIFT_CAP);
    }
    for (chain, orig_pts) in graph.chains.iter_mut().zip(orig_samples.iter()) {
        for (p, &orig) in chain.samples.iter_mut().zip(orig_pts.iter()) {
            if !p.x.is_finite() || !p.y.is_finite() {
                *p = orig;
            } else {
                *p = clamp_shift(orig, *p, SAFE_SHIFT_CAP);
            }
        }
        let start_pos = graph.nodes[chain.start_node].pos;
        let end_pos = graph.nodes[chain.end_node].pos;
        if let Some(first) = chain.samples.first_mut() {
            *first = start_pos;
        }
        if let Some(last) = chain.samples.last_mut() {
            *last = end_pos;
        }
    }
}

fn clamp_shift(orig: Point2D<f64>, cur: Point2D<f64>, cap: f64) -> Point2D<f64> {
    let (dx, dy) = (cur.x - orig.x, cur.y - orig.y);
    let d = (dx * dx + dy * dy).sqrt();
    if d <= cap || !d.is_finite() {
        return cur;
    }
    let scale = cap / d;
    Point2D::new(orig.x + dx * scale, orig.y + dy * scale)
}
