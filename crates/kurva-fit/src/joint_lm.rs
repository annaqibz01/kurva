//! Coupled 10-DOF Joint Levenberg-Marquardt solver using exact analytical Green's Theorem
//! coverage Jacobians, adaptive SI-MVC + G2 residuals, and anti-SelfX guards.

use kurva_types::VectorGraph;

use crate::bezigon_energy::seg_valid;
use crate::bezigon_junction::{init_base_cov, pair_bbox_window, region_lin};
use crate::contrast_fairing::{chain_delta_l, fairness_multiplier, should_run_greens_opt};
use crate::graph_fit::is_collinear_bezier;
use crate::green_cov::OklabImage;
use crate::green_jacobian::accumulate_cubic_window_jacobian;
use crate::joint_lm_math::{
    assemble_pair_normal_eqs, eval_pair_cost, pack_pair, solve_damped_10x10, unpack_pair,
};
use crate::simvc::clamp_handle_ratio;
use crate::simvc_guard::pair_self_intersects;

const MAX_WINDOWS_PER_CHAIN: usize = 64;
const MAX_WINDOW_PIXELS: usize = 256;
const MAX_LM_ITERS: usize = 4;
const MAX_TOTAL_SHIFT: f64 = 0.45;

/// Compute adaptive `(w_mvc, w_g2)` weights from `profile_mlp` hints and contrast multiplier.
pub(crate) fn adaptive_mvc_weights(graph: &VectorGraph, curv_mult: f64) -> (f64, f64) {
    let lambda_mlp = graph.adaptive_mvc_lambda.unwrap_or(0.25).clamp(0.05, 10.0);
    let qf = graph.estimated_qf.unwrap_or(1.0).clamp(0.0, 1.0);
    let qf_boost = if qf < 0.78 {
        1.0 + 3.0 * (0.78 - qf)
    } else {
        1.0
    };
    let scale = (lambda_mlp / 0.25).sqrt() * qf_boost * curv_mult.max(1.0).sqrt();
    (0.015 * scale, 0.08 * scale)
}

/// Optimize G1 chains with coupled 10-DOF Levenberg-Marquardt over analytical Green Jacobians.
pub(crate) fn optimize_chains_joint_lm(graph: &mut VectorGraph, target: &OklabImage) {
    let mut flat = Vec::new();
    for c_idx in 0..graph.chains.len() {
        let ch = &graph.chains[c_idx];
        if !ch.primitives.is_empty()
            || ch.segments.len() < 2
            || ch.segments.iter().all(|&s| is_collinear_bezier(s))
        {
            continue;
        }
        let Some((ll, rl)) =
            region_lin(graph, ch.left_region).zip(region_lin(graph, ch.right_region))
        else {
            continue;
        };
        let delta_l = chain_delta_l(graph, ch);
        if !should_run_greens_opt(delta_l) {
            continue;
        }
        let (w_mvc, w_g2) = adaptive_mvc_weights(graph, fairness_multiplier(delta_l));
        let seg_len = ch.segments.len();

        for k in 0..(seg_len - 1).min(MAX_WINDOWS_PER_CHAIN) {
            let (s0, s1) = (
                graph.chains[c_idx].segments[k],
                graph.chains[c_idx].segments[k + 1],
            );
            let Some((x0, y0, win_w, win_h)) = pair_bbox_window(s0, s1, target) else {
                continue;
            };
            let wn = win_w.saturating_mul(win_h);
            if wn == 0 || wn > MAX_WINDOW_PIXELS {
                continue;
            }
            let base_cov = init_base_cov(&[s0, s1], x0, y0, win_w, win_h, &mut flat);
            let (mut orig_cov, mut cur_cov) = (vec![0.0_f64; wn], vec![0.0_f64; wn]);
            let (mut cur_dcov, mut dcov_b) = (vec![[0.0_f64; 8]; wn], vec![[0.0_f64; 8]; wn]);
            accumulate_cubic_window_jacobian(
                &s0,
                1.0,
                x0,
                y0,
                win_w,
                win_h,
                &mut orig_cov,
                &mut cur_dcov,
            );
            accumulate_cubic_window_jacobian(
                &s1,
                1.0,
                x0,
                y0,
                win_w,
                win_h,
                &mut orig_cov,
                &mut cur_dcov,
            );

            let orig = pack_pair(s0, s1);
            let (mut cur, mut lambda_lm) = (orig, 1.0e-2);
            for _ in 0..MAX_LM_ITERS {
                let (ta, tb) = unpack_pair(s0, s1, &cur);
                let Some((cost, h, g)) = assemble_pair_normal_eqs(
                    &ta,
                    &tb,
                    ll,
                    rl,
                    &base_cov,
                    &orig_cov,
                    x0,
                    y0,
                    win_w,
                    win_h,
                    target,
                    w_mvc,
                    w_g2,
                    &mut cur_cov,
                    &mut cur_dcov,
                    &mut dcov_b,
                ) else {
                    break;
                };
                let Some(delta) = solve_damped_10x10(&h, &g, lambda_lm) else {
                    lambda_lm *= 4.0;
                    continue;
                };
                if delta.iter().map(|d| d * d).sum::<f64>().sqrt() <= 1.0e-6 {
                    break;
                }
                let mut cand = cur;
                for d in 0..10 {
                    cand[d] = (cur[d] + delta[d])
                        .clamp(orig[d] - MAX_TOTAL_SHIFT, orig[d] + MAX_TOTAL_SHIFT);
                }
                let (mut ca, mut cb) = unpack_pair(s0, s1, &cand);
                clamp_handle_ratio(&mut ca);
                clamp_handle_ratio(&mut cb);
                if !seg_valid(&ca) || !seg_valid(&cb) || pair_self_intersects(&ca, &cb) {
                    lambda_lm = (lambda_lm * 4.0).min(1.0e4);
                    continue;
                }
                let Some(new_cost) = eval_pair_cost(
                    &ca,
                    &cb,
                    ll,
                    rl,
                    &base_cov,
                    &orig_cov,
                    x0,
                    y0,
                    win_w,
                    win_h,
                    target,
                    w_mvc,
                    w_g2,
                    &mut cur_cov,
                    &mut cur_dcov,
                ) else {
                    lambda_lm = (lambda_lm * 4.0).min(1.0e4);
                    continue;
                };
                let pred_red: f64 = (0..10).map(|i| -0.5 * delta[i] * g[i]).sum();
                if new_cost < cost - 1.0e-6
                    && pred_red > 1.0e-12
                    && (cost - new_cost) / pred_red > 0.0
                {
                    cur = pack_pair(ca, cb);
                    graph.chains[c_idx].segments[k] = ca;
                    graph.chains[c_idx].segments[k + 1] = cb;
                    lambda_lm = (lambda_lm / 3.0).max(1.0e-4);
                } else {
                    lambda_lm = (lambda_lm * 4.0).min(1.0e4);
                }
            }
        }
    }
}
