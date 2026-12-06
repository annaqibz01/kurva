//! Cost terms and canonical orientation helpers for 4-term PolyFit DP.

use kurva_types::{GraphChain, GraphNode, Point2D};

use crate::polyfit_corner::point_seg_dist_sq;

const WEIGHT_SCALE: f64 = 1.0;
const EPS_MIN: f64 = 1.0e-9;

pub(crate) struct ChainCtx<'a> {
    pub(crate) eps_sq: f64,
    pub(crate) clearance_sq: f64,
    pub(crate) nodes: &'a [GraphNode],
    pub(crate) chain: &'a GraphChain,
}

pub(crate) fn eval_edge_base(
    pts: &[Point2D<f64>],
    i: usize,
    j: usize,
    ctx: &ChainCtx<'_>,
) -> Option<f64> {
    let a = pts[i];
    let b = pts[j];
    let mut sse = 0.0;
    if j > i + 1 {
        for &p in &pts[(i + 1)..j] {
            let d_sq = point_seg_dist_sq(p, a, b);
            if d_sq > ctx.eps_sq {
                return None;
            }
            sse += d_sq;
        }
        if ctx.clearance_sq > 0.0
            && ctx.nodes.iter().any(|node| {
                node.id != ctx.chain.start_node
                    && node.id != ctx.chain.end_node
                    && point_seg_dist_sq(node.pos, a, b) < ctx.clearance_sq
            })
        {
            return None;
        }
    }
    let f_acc = 1.25 * (sse / ctx.eps_sq);
    let seg_len = a.distance_squared(b).sqrt();
    let f_simp = 0.5 * WEIGHT_SCALE * (1.0 + ctx.eps_sq) * (1.0 + 0.25 / (seg_len + 0.5));
    Some(f_acc + f_simp)
}

pub(crate) fn continuity_cost(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    let theta = unsigned_turn_rad(a, b, c);
    0.5 * theta * theta
}

pub(crate) fn curvature_var_cost(
    g: Point2D<f64>,
    p: Point2D<f64>,
    i: Point2D<f64>,
    j: Point2D<f64>,
) -> f64 {
    let k1 = discrete_curvature(g, p, i);
    let k2 = discrete_curvature(p, i, j);
    let dk = k2 - k1;
    let len = p.distance_squared(i).sqrt().max(EPS_MIN);
    dk * dk * len
}

fn discrete_curvature(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    let (ux, uy) = (b.x - a.x, b.y - a.y);
    let (vx, vy) = (c.x - b.x, c.y - b.y);
    let lu = (ux * ux + uy * uy).sqrt();
    let lv = (vx * vx + vy * vy).sqrt();
    if lu <= EPS_MIN || lv <= EPS_MIN {
        return 0.0;
    }
    let dot = ((ux * vx + uy * vy) / (lu * lv)).clamp(-1.0, 1.0);
    let cross = (ux * vy - uy * vx) / (lu * lv);
    let angle = cross.atan2(dot);
    let avg_len = 0.5 * (lu + lv);
    angle / avg_len.max(EPS_MIN)
}

fn unsigned_turn_rad(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    let (ux, uy) = (b.x - a.x, b.y - a.y);
    let (vx, vy) = (c.x - b.x, c.y - b.y);
    let lu = (ux * ux + uy * uy).sqrt();
    let lv = (vx * vx + vy * vy).sqrt();
    if lu <= EPS_MIN || lv <= EPS_MIN {
        return 0.0;
    }
    ((ux * vx + uy * vy) / (lu * lv)).clamp(-1.0, 1.0).acos()
}

pub(crate) fn is_canonical_forward(pts: &[Point2D<f64>]) -> bool {
    let n = pts.len();
    for k in 0..(n / 2) {
        let a = pts[k];
        let b = pts[n - 1 - k];
        if (a.x - b.x).abs() > 1.0e-12 {
            return a.x < b.x;
        }
        if (a.y - b.y).abs() > 1.0e-12 {
            return a.y < b.y;
        }
    }
    true
}

pub(crate) fn farthest_index(pts: &[Point2D<f64>], origin: Point2D<f64>) -> usize {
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

pub(crate) fn thin_collinear(pts: &[Point2D<f64>]) -> (Vec<Point2D<f64>>, Vec<usize>) {
    if pts.len() <= 2 {
        return (pts.to_vec(), (0..pts.len()).collect());
    }
    let mut out_pts = vec![pts[0]];
    let mut out_idx = vec![0usize];
    for i in 1..(pts.len() - 1) {
        let a = *out_pts.last().unwrap_or(&pts[0]);
        let b = pts[i + 1];
        if point_seg_dist_sq(pts[i], a, b) > 1.0e-10 {
            out_pts.push(pts[i]);
            out_idx.push(i);
        }
    }
    out_pts.push(pts[pts.len() - 1]);
    out_idx.push(pts.len() - 1);
    (out_pts, out_idx)
}
