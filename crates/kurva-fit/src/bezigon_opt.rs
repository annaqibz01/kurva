//! Direct 10-DOF overlapped piecewise bezigon optimizer.

use kurva_types::{BezierSegment, FitQualityReport, IndexedRaster, Point2D, VectorGraph};

use crate::bezigon_energy::{align_knots_subpixel, prior_energy_pair_weighted};
use crate::bezigon_junction::{init_base_cov, optimize_junctions, pair_bbox_window, region_lin};
use crate::bezigon_radial::calibrate_radial_primitives;
use crate::contrast_fairing::{chain_delta_l, fair_low_contrast_chains, fairness_multiplier};
use crate::graph_fit::{fit_graph, segments_to_primitives};
use crate::green_cov::{evaluate_graph_visual_error, narrow_band_window_loss, OklabImage};
use crate::{report, FitError};

const MAX_SWEEPS: usize = 2;
const MAX_WINDOWS_PER_CHAIN: usize = 64;
const MAX_LINE_SEARCH_STEPS: usize = 6;
const MAX_WINDOW_PIXELS: usize = 256;
const HIGH_RES_PIXEL_THRESHOLD: usize = 1_048_576;
const FD_EPS: f64 = 0.02;
const MAX_STEP_SHIFT: f64 = 0.25;

/// Fit every canonical [`GraphChain`] and refine curves and `valence >= 3` junctions
/// against analytical Green's Theorem pixel coverage.
pub fn fit_and_optimize_graph(
    graph: &VectorGraph,
    raster: &IndexedRaster,
    source_rgb: Option<&[u8]>,
    error_threshold: f64,
) -> Result<(VectorGraph, FitQualityReport), FitError> {
    let mut out = fit_graph(graph, error_threshold)?;
    let pixel_count = raster.width.saturating_mul(raster.height);
    if out.is_pixel_art
        || pixel_count == 0
        || pixel_count > HIGH_RES_PIXEL_THRESHOLD
        || out.chains.is_empty()
    {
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
    for _sweep in 0..MAX_SWEEPS {
        optimize_chains_10dof(&mut out, &target);
        optimize_junctions(&mut out, &target, &orig_nodes);
    }
    fair_low_contrast_chains(&mut out);
    crate::parallel_stroke::fair_parallel_strokes(&mut out);
    crate::symmetry_snap::snap_bilateral_symmetry(&mut out, Some(raster));
    for chain in &mut out.chains {
        chain.primitives = segments_to_primitives(&chain.segments);
    }

    let (vis_rmse, max_residual) = evaluate_graph_visual_error(&out, &target);
    let paths = out.to_vector_paths();
    let mut rep = report::build_quality_report(&[], &paths);
    rep.vis_rmse = vis_rmse;
    rep.max_residual = max_residual;
    Ok((out, rep))
}

fn optimize_chains_10dof(graph: &mut VectorGraph, target: &OklabImage) {
    let mut flat = Vec::new();
    for c_idx in 0..graph.chains.len() {
        if !graph.chains[c_idx].primitives.is_empty()
            || graph.chains[c_idx]
                .segments
                .iter()
                .all(|&s| crate::graph_fit::is_collinear_bezier(s))
        {
            continue;
        }
        let seg_len = graph.chains[c_idx].segments.len();
        if seg_len < 2 {
            continue;
        }
        let left_lin = region_lin(graph, graph.chains[c_idx].left_region);
        let right_lin = region_lin(graph, graph.chains[c_idx].right_region);
        let Some((ll, rl)) = left_lin.zip(right_lin) else {
            continue;
        };
        let delta_l = chain_delta_l(graph, &graph.chains[c_idx]);
        if !crate::contrast_fairing::should_run_greens_opt(delta_l) {
            continue;
        }
        let curv_mult = fairness_multiplier(delta_l);

        for k in 0..(seg_len - 1).min(MAX_WINDOWS_PER_CHAIN) {
            let s0 = graph.chains[c_idx].segments[k];
            let s1 = graph.chains[c_idx].segments[k + 1];
            let Some((x0, y0, win_w, win_h)) = pair_bbox_window(s0, s1, target) else {
                continue;
            };
            if win_w.saturating_mul(win_h) > MAX_WINDOW_PIXELS {
                continue;
            }
            let base_cov = init_base_cov(&[s0, s1], x0, y0, win_w, win_h, &mut flat);
            let eval_fn = |a: BezierSegment, b: BezierSegment| -> Option<f64> {
                let prior = prior_energy_pair_weighted(&a, &b, curv_mult)?;
                let vis = narrow_band_window_loss(
                    &[s0, s1],
                    &[a, b],
                    ll,
                    rl,
                    &base_cov,
                    x0,
                    y0,
                    win_w,
                    win_h,
                    target,
                );
                Some(vis + prior)
            };

            let Some(cur_e) = eval_fn(s0, s1) else {
                continue;
            };
            let orig_coords = [
                s0.p1.x, s0.p1.y, s0.p2.x, s0.p2.y, s0.p3.x, s0.p3.y, s1.p1.x, s1.p1.y, s1.p2.x,
                s1.p2.y,
            ];
            let mut coords = orig_coords;
            let mut grad = [0.0_f64; 10];
            for d in 0..10 {
                let orig = coords[d];
                coords[d] = orig + FD_EPS;
                let (a_p, b_p) = unpack_pair(s0, s1, &coords);
                coords[d] = orig - FD_EPS;
                let (a_m, b_m) = unpack_pair(s0, s1, &coords);
                coords[d] = orig;
                if let (Some(ep), Some(em)) = (eval_fn(a_p, b_p), eval_fn(a_m, b_m)) {
                    grad[d] = (ep - em) / (2.0 * FD_EPS);
                }
            }
            let g_norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !g_norm.is_finite() || g_norm <= 1.0e-6 {
                continue;
            }
            let mut alpha = MAX_STEP_SHIFT / g_norm.max(1.0);
            for _ in 0..MAX_LINE_SEARCH_STEPS {
                if alpha < 1.0e-4 {
                    break;
                }
                let mut trial = coords;
                for d in 0..10 {
                    trial[d] = (coords[d] - alpha * grad[d])
                        .clamp(orig_coords[d] - 0.45, orig_coords[d] + 0.45);
                }
                let (ta, tb) = unpack_pair(s0, s1, &trial);
                if let Some(te) = eval_fn(ta, tb) {
                    if cur_e - te > 1.0e-7 && te < cur_e - 1.0e-3 {
                        graph.chains[c_idx].segments[k] = ta;
                        graph.chains[c_idx].segments[k + 1] = tb;
                        break;
                    }
                }
                alpha *= 0.4;
            }
        }
    }
}

fn unpack_pair(
    s0: BezierSegment,
    s1: BezierSegment,
    c: &[f64; 10],
) -> (BezierSegment, BezierSegment) {
    let knot = Point2D::new(c[4], c[5]);
    (
        BezierSegment {
            p0: s0.p0,
            p1: Point2D::new(c[0], c[1]),
            p2: Point2D::new(c[2], c[3]),
            p3: knot,
        },
        BezierSegment {
            p0: knot,
            p1: Point2D::new(c[6], c[7]),
            p2: Point2D::new(c[8], c[9]),
            p3: s1.p3,
        },
    )
}

#[cfg(test)]
#[path = "bezigon_tests.rs"]
mod tests;
