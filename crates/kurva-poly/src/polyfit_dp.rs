//! Perception-aligned 4-term PolyFit dynamic programming for `VectorGraph` chains.
//!
//! Implements the Dominici et al. (SIGGRAPH 2020) energy:
//! `C(P) = sum f_acc + sum f_cont + 0.25 * sum f_cv + sum f_simp`
//! with canonical orientation for exact reversal equivariance.

use kurva_types::{GraphChain, GraphNode, Point2D};

use crate::polyfit_corner::{classify_vertex, is_endpoint_corner, CornerClass};
use crate::polyfit_cost::{
    continuity_cost, curvature_var_cost, eval_edge_base, farthest_index, is_canonical_forward,
    thin_collinear, ChainCtx,
};

const OMEGA_CV: f64 = 0.25;

/// Output of PolyFit DP chain simplification and 4-way corner classification.
pub(crate) struct PolyFitResult {
    pub(crate) samples: Vec<Point2D<f64>>,
    pub(crate) is_corner_start: bool,
    pub(crate) is_corner_end: bool,
    #[allow(dead_code)]
    pub(crate) corner_classes: Vec<CornerClass>,
    pub(crate) inflection_indices: Vec<usize>,
}

/// Simplify a single `GraphChain` using 4-term PolyFit DP and 3-way corner classification.
#[allow(dead_code)]
pub(crate) fn polyfit_simplify_chain(
    raw: &[Point2D<f64>],
    eps: f64,
    clearance_sq: f64,
    nodes: &[GraphNode],
    chain: &GraphChain,
    corner_threshold_deg: f64,
) -> PolyFitResult {
    polyfit_simplify_chain_with_contrast(
        raw,
        eps,
        clearance_sq,
        nodes,
        chain,
        corner_threshold_deg,
        1.0,
    )
}

/// Simplify a single `GraphChain` with contrast-aware micro-corner preservation.
pub(crate) fn polyfit_simplify_chain_with_contrast(
    raw: &[Point2D<f64>],
    eps: f64,
    clearance_sq: f64,
    nodes: &[GraphNode],
    chain: &GraphChain,
    corner_threshold_deg: f64,
    delta_l: f64,
) -> PolyFitResult {
    let n = raw.len();
    if n <= 2 {
        return PolyFitResult {
            samples: raw.to_vec(),
            is_corner_start: nodes[chain.start_node].valence >= 3,
            is_corner_end: nodes[chain.end_node].valence >= 3,
            corner_classes: Vec::new(),
            inflection_indices: Vec::new(),
        };
    }

    let reversed = !is_canonical_forward(raw);
    let ordered_full: Vec<Point2D<f64>> = if reversed {
        raw.iter().copied().rev().collect()
    } else {
        raw.to_vec()
    };
    let (ordered, orig_idx) = thin_collinear(&ordered_full);

    let eff_eps = if eps >= 1.2 {
        eps * 0.85
    } else {
        (eps * 0.50).max(0.12)
    };
    let ctx = ChainCtx {
        eps_sq: (eff_eps * eff_eps).max(1.0e-12),
        clearance_sq,
        nodes,
        chain,
    };

    let locked_micro = crate::micro_corner::detect_locked_micro_corners(&ordered, delta_l);
    let mut anchors = vec![0usize];
    if chain.start_node == chain.end_node && ordered.len() >= 4 {
        anchors.push(farthest_index(&ordered, ordered[0]));
    }
    for i in 1..ordered.len().saturating_sub(1) {
        if crate::polyfit_corner::turning_angle_deg(ordered[i - 1], ordered[i], ordered[i + 1])
            >= corner_threshold_deg
        {
            anchors.push(i);
        }
    }
    anchors.extend(locked_micro.iter().copied());
    anchors.push(ordered.len() - 1);
    anchors.sort_unstable();
    anchors.dedup();
    crate::micro_corner::split_bounded_anchors(&ordered, &mut anchors, 120);

    let mut kept_indices = vec![0usize];
    for w in anchors.windows(2) {
        let sub = solve_polyfit_dp(&ordered[w[0]..=w[1]], &ctx);
        for &r in sub.iter().skip(1) {
            kept_indices.push(w[0] + r);
        }
    }
    kept_indices = kept_indices.into_iter().map(|i| orig_idx[i]).collect();

    let mut locked_raw: Vec<usize> = locked_micro.iter().map(|&i| orig_idx[i]).collect();
    if reversed {
        kept_indices = kept_indices.into_iter().map(|i| n - 1 - i).rev().collect();
        locked_raw = locked_raw.into_iter().map(|i| n - 1 - i).collect();
    }
    locked_raw.sort_unstable();

    let samples: Vec<Point2D<f64>> = kept_indices.iter().map(|&i| raw[i]).collect();
    let is_closed = chain.start_node == chain.end_node;
    let mut corner_classes = Vec::with_capacity(kept_indices.len().saturating_sub(2));
    let mut geom_classes = Vec::with_capacity(kept_indices.len().saturating_sub(2));
    let mut batch_slots = Vec::new();
    let mut batch_windows = Vec::new();

    for idx in 1..kept_indices.len().saturating_sub(1) {
        let i_prev = kept_indices[idx - 1];
        let i_mid = kept_indices[idx];
        let i_next = kept_indices[idx + 1];
        if locked_raw.binary_search(&i_mid).is_ok() {
            geom_classes.push(CornerClass::LineLine);
            corner_classes.push(CornerClass::LineLine);
            continue;
        }
        let geom_class = classify_vertex(raw, i_prev, i_mid, i_next, corner_threshold_deg);
        geom_classes.push(geom_class);
        corner_classes.push(geom_class);
        batch_slots.push(corner_classes.len() - 1);
        batch_windows.push(crate::tiny_mlp_corner::build_window_from_chain(
            &samples, idx, is_closed,
        ));
    }

    if !batch_windows.is_empty() {
        let preds = crate::tiny_mlp_corner::predict_corner_classes_batch(&batch_windows, None);
        for (slot, pred) in batch_slots.into_iter().zip(preds) {
            if let Some(cls) = pred {
                corner_classes[slot] = cls;
            }
        }
    }

    let valence_start = nodes[chain.start_node].valence >= 3;
    let valence_end = nodes[chain.end_node].valence >= 3;
    let is_corner_start = valence_start || is_endpoint_corner(&samples, true, corner_threshold_deg);
    let is_corner_end = valence_end || is_endpoint_corner(&samples, false, corner_threshold_deg);

    let inflection_indices = collect_inflection_indices(&samples, &corner_classes);

    PolyFitResult {
        samples,
        is_corner_start,
        is_corner_end,
        corner_classes,
        inflection_indices,
    }
}

fn signed_turn_rad(pts: &[Point2D<f64>], idx: usize) -> f64 {
    let (ax, ay) = (pts[idx].x - pts[idx - 1].x, pts[idx].y - pts[idx - 1].y);
    let (bx, by) = (pts[idx + 1].x - pts[idx].x, pts[idx + 1].y - pts[idx].y);
    if ax.hypot(ay) <= 1.0e-9 || bx.hypot(by) <= 1.0e-9 {
        return 0.0;
    }
    (ax * by - ay * bx).atan2(ax * bx + ay * by)
}

fn collect_inflection_indices(
    samples: &[Point2D<f64>],
    corner_classes: &[CornerClass],
) -> Vec<usize> {
    let min_turn = 4.0_f64.to_radians();
    let mut out = Vec::new();
    for (slot, &cls) in corner_classes.iter().enumerate() {
        let idx = slot + 1;
        if cls == CornerClass::InflectionAnchor {
            out.push(idx);
        } else if cls == CornerClass::SingleCurve && idx >= 2 && idx + 2 < samples.len() {
            let t_prev = signed_turn_rad(samples, idx - 1);
            let t_curr = signed_turn_rad(samples, idx);
            let t_next = signed_turn_rad(samples, idx + 1);
            if t_prev * t_next < 0.0
                && t_prev.abs() >= min_turn
                && t_next.abs() >= min_turn
                && t_curr.abs() <= t_prev.abs().min(t_next.abs())
            {
                out.push(idx);
            }
        }
    }
    out
}

fn solve_polyfit_dp(pts: &[Point2D<f64>], ctx: &ChainCtx<'_>) -> Vec<usize> {
    let n = pts.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let span_cap = if ctx.eps_sq >= 1.44 { 96 } else { 64 };
    let max_span = span_cap.min(n - 1);
    let stride = max_span + 1;

    let mut cost = vec![f64::INFINITY; n * stride];
    let mut back = vec![usize::MAX; n * stride];
    let mut edge_base = vec![f64::INFINITY; n * stride];

    for i in 0..n - 1 {
        let limit = (i + max_span).min(n - 1);
        for j in (i + 1)..=limit {
            if let Some(c) = eval_edge_base(pts, i, j, ctx) {
                edge_base[i * stride + (j - i)] = c;
            }
        }
    }

    for j in 1..=max_span.min(n - 1) {
        let base = edge_base[j];
        if base.is_finite() {
            cost[j] = base;
            back[j] = 0;
        }
    }

    for i in 1..n - 1 {
        let p_start = i.saturating_sub(max_span);
        let j_limit = (i + max_span).min(n - 1);
        for j in (i + 1)..=j_limit {
            let base = edge_base[i * stride + (j - i)];
            if !base.is_finite() {
                continue;
            }
            let mut best_c = f64::INFINITY;
            let mut best_p = usize::MAX;
            for p in p_start..i {
                let prev_c = cost[p * stride + (i - p)];
                if !prev_c.is_finite() {
                    continue;
                }
                let f_cont = continuity_cost(pts[p], pts[i], pts[j]);
                let g = back[p * stride + (i - p)];
                let f_cv = if g != usize::MAX && g < p {
                    OMEGA_CV * curvature_var_cost(pts[g], pts[p], pts[i], pts[j])
                } else {
                    0.0
                };
                let cand = prev_c + base + f_cont + f_cv;
                if cand.is_finite() && cand < best_c {
                    best_c = cand;
                    best_p = p;
                }
            }
            if best_p != usize::MAX {
                cost[i * stride + (j - i)] = best_c;
                back[i * stride + (j - i)] = best_p;
            }
        }
    }

    let mut best_total = f64::INFINITY;
    let mut best_i = n - 2;
    let i_start = (n - 1).saturating_sub(max_span);
    for i in i_start..n - 1 {
        let c = cost[i * stride + (n - 1 - i)];
        if c.is_finite() && c < best_total {
            best_total = c;
            best_i = i;
        }
    }
    if !best_total.is_finite() {
        return (0..n).collect();
    }

    let mut path = vec![n - 1, best_i];
    let (mut cur_i, mut cur_j, mut guard) = (best_i, n - 1, 0usize);
    while cur_i > 0 && guard < n {
        guard += 1;
        let prev = back[cur_i * stride + (cur_j - cur_i)];
        if prev == usize::MAX || prev >= cur_i {
            break;
        }
        path.push(prev);
        cur_j = cur_i;
        cur_i = prev;
    }
    if *path.last().unwrap_or(&1) != 0 {
        path.push(0);
    }
    path.reverse();
    path
}

#[cfg(test)]
#[path = "polyfit_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "polyfit_inflection_tests.rs"]
mod inflection_tests;
