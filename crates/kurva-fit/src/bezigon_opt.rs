//! Coupled Joint Levenberg-Marquardt piecewise bezigon optimizer.

use kurva_types::{FitQualityReport, IndexedRaster, Point2D, VectorGraph};

use crate::bezigon_energy::align_knots_subpixel;
use crate::bezigon_radial::calibrate_radial_primitives;
use crate::graph_fit::{fit_graph, segments_to_primitives};
use crate::green_cov::{evaluate_graph_visual_error, OklabImage};
use crate::joint_lm::optimize_chains_joint_lm;
use crate::joint_lm_junction::optimize_junctions_joint_lm;
use crate::simvc::init_hobby_handles;
use crate::simvc_guard::{sanitize_chain_self_intersections, sanitize_graph_self_intersections};
use crate::{report, FitError};

const MAX_SWEEPS: usize = 2;
const HIGH_RES_PIXEL_THRESHOLD: usize = 1_048_576;

/// Fit every canonical [`GraphChain`] and refine curves and `valence >= 3` junctions
/// against analytical Green's Theorem pixel coverage using coupled Joint LM.
pub fn fit_and_optimize_graph(
    graph: &VectorGraph,
    raster: &IndexedRaster,
    source_rgb: Option<&[u8]>,
    error_threshold: f64,
) -> Result<(VectorGraph, FitQualityReport), FitError> {
    let mut out = fit_graph(graph, error_threshold)?;
    let pixel_count = raster.width.saturating_mul(raster.height);
    if out.is_pixel_art || pixel_count == 0 || out.chains.is_empty() {
        if !out.is_pixel_art {
            align_knots_subpixel(&mut out, source_rgb, raster.width, raster.height);
        }
        for chain in &mut out.chains {
            chain.primitives = segments_to_primitives(&chain.segments);
        }
        let paths = out.to_vector_paths();
        let rep = report::build_quality_report(&[], &paths);
        return Ok((out, rep));
    }

    let orig_nodes: Vec<Point2D<f64>> = out.nodes.iter().map(|n| n.pos).collect();
    let target = OklabImage::from_inputs(raster, source_rgb);
    calibrate_radial_primitives(&mut out, &target);

    for chain in &mut out.chains {
        init_hobby_handles(chain);
    }
    for _sweep in 0..MAX_SWEEPS {
        optimize_chains_joint_lm(&mut out, &target);
        optimize_junctions_joint_lm(&mut out, &target, &orig_nodes);
    }

    crate::contrast_fairing::fair_low_contrast_chains(&mut out);
    crate::parallel_stroke::fair_parallel_strokes(&mut out);
    crate::symmetry_snap::snap_bilateral_symmetry(&mut out, Some(raster));
    if crate::extrema_anchor::reanchor_graph_extrema(&mut out) {
        reoptimize_extrema_arms(&mut out, &target);
    }
    crate::globfit_2d::solve_globfit_2d(&mut out);
    for chain in &mut out.chains {
        sanitize_chain_self_intersections(chain);
    }
    sanitize_graph_self_intersections(&mut out);
    for chain in &mut out.chains {
        chain.primitives = segments_to_primitives(&chain.segments);
    }

    let (vis_rmse, max_residual) = if pixel_count <= HIGH_RES_PIXEL_THRESHOLD {
        evaluate_graph_visual_error(&out, &target)
    } else {
        (0.0, 0.0)
    };
    let paths = out.to_vector_paths();
    let mut rep = report::build_quality_report(&[], &paths);
    rep.vis_rmse = vis_rmse;
    rep.max_residual = max_residual;
    Ok((out, rep))
}

fn reoptimize_extrema_arms(graph: &mut VectorGraph, target: &OklabImage) {
    let mut flat = Vec::new();
    for c_idx in 0..graph.chains.len() {
        let ch = &graph.chains[c_idx];
        if !ch.primitives.is_empty() || ch.segments.len() < 2 {
            continue;
        }
        let Some((ll, rl)) = crate::bezigon_junction::region_lin(graph, ch.left_region)
            .zip(crate::bezigon_junction::region_lin(graph, ch.right_region))
        else {
            continue;
        };
        let delta_l = crate::contrast_fairing::chain_delta_l(graph, ch);
        if !crate::contrast_fairing::should_run_greens_opt(delta_l) {
            continue;
        }
        let (w_mvc, w_g2) = crate::joint_lm::adaptive_mvc_weights(
            graph,
            crate::contrast_fairing::fairness_multiplier(delta_l),
        );
        let seg_len = ch.segments.len();
        for k in 0..(seg_len - 1).min(64) {
            let (s0, s1) = (
                graph.chains[c_idx].segments[k],
                graph.chains[c_idx].segments[k + 1],
            );
            let is_x_ext = (s0.p2.x - s0.p3.x).abs() <= 1e-6 && (s1.p1.x - s1.p0.x).abs() <= 1e-6;
            let is_y_ext = (s0.p2.y - s0.p3.y).abs() <= 1e-6 && (s1.p1.y - s1.p0.y).abs() <= 1e-6;
            if !is_x_ext && !is_y_ext {
                continue;
            }
            let Some((x0, y0, win_w, win_h)) =
                crate::bezigon_junction::pair_bbox_window(s0, s1, target)
            else {
                continue;
            };
            let wn = win_w.saturating_mul(win_h);
            if wn == 0 || wn > 256 {
                continue;
            }
            let base_cov =
                crate::bezigon_junction::init_base_cov(&[s0, s1], x0, y0, win_w, win_h, &mut flat);
            let (mut orig_cov, mut cur_cov) = (vec![0.0_f64; wn], vec![0.0_f64; wn]);
            let mut cur_dcov = vec![[0.0_f64; 8]; wn];
            crate::green_jacobian::accumulate_cubic_window_jacobian(
                &s0,
                1.0,
                x0,
                y0,
                win_w,
                win_h,
                &mut orig_cov,
                &mut cur_dcov,
            );
            crate::green_jacobian::accumulate_cubic_window_jacobian(
                &s1,
                1.0,
                x0,
                y0,
                win_w,
                win_h,
                &mut orig_cov,
                &mut cur_dcov,
            );
            let mut best = (s0, s1);
            let mut best_cost = crate::joint_lm_math::eval_pair_cost(
                &s0,
                &s1,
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
            );
            for &a_scale in &[0.7_f64, 0.85, 1.0, 1.15, 1.3] {
                for &b_scale in &[0.7_f64, 0.85, 1.0, 1.15, 1.3] {
                    if (a_scale - 1.0).abs() < 1e-6 && (b_scale - 1.0).abs() < 1e-6 {
                        continue;
                    }
                    let mut c0 = s0;
                    let mut c1 = s1;
                    c0.p2 = Point2D::new(
                        s0.p3.x + (s0.p2.x - s0.p3.x) * a_scale,
                        s0.p3.y + (s0.p2.y - s0.p3.y) * a_scale,
                    );
                    c1.p1 = Point2D::new(
                        s1.p0.x + (s1.p1.x - s1.p0.x) * b_scale,
                        s1.p0.y + (s1.p1.y - s1.p0.y) * b_scale,
                    );
                    crate::simvc::clamp_handle_ratio(&mut c0);
                    crate::simvc::clamp_handle_ratio(&mut c1);
                    if crate::simvc_guard::pair_self_intersects(&c0, &c1) {
                        continue;
                    }
                    let cost = crate::joint_lm_math::eval_pair_cost(
                        &c0,
                        &c1,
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
                    );
                    if cost < best_cost {
                        best_cost = cost;
                        best = (c0, c1);
                    }
                }
            }
            graph.chains[c_idx].segments[k] = best.0;
            graph.chains[c_idx].segments[k + 1] = best.1;
        }
    }
}

#[cfg(test)]
#[path = "bezigon_tests.rs"]
mod tests;
