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
    crate::extrema_anchor::reanchor_graph_extrema(&mut out);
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

#[cfg(test)]
#[path = "bezigon_tests.rs"]
mod tests;
