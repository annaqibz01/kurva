//! ORPHEUS-v2 variational cubic Bezier fitting.
//!
//! Orthogonal-Footpoint Regularised parameterisation over a Hermite-reduced basis:
//! shared knots `Q_k`, shared tangent magnitudes `tau_k` and shared unit directions
//! `d_k` make interior G1 continuity structural rather than a penalty. The inner
//! bounded quadratic program (knot drift along the chord plus tangent magnitude) is
//! solved by PDAS over a banded Cholesky factorisation; the outer Gauss-Newton step
//! rotates the interior directions inside a trust region. Spans are split at the
//! curvature-weighted worst deviation until the sample error drops below the
//! requested threshold.
#![forbid(unsafe_code)]

mod angular;
mod area_moment_math;
mod area_moment_subdiv;
mod banded;
mod bezigon_energy;
mod bezigon_junction;
mod bezigon_opt;
mod bezigon_radial;
mod circle;
mod contrast_fairing;
mod curve;
mod decompose;
mod ellipse;
mod ellipse_math;
mod energy;
mod error;
mod extrema_anchor;
pub mod globfit_2d;
mod globfit_solve;
mod graph_fit;
mod green_clip;
mod green_cov;
mod green_jacobian;
#[cfg(test)]
mod green_lm_tests;
mod green_roots;
mod joint_lm;
mod joint_lm_junction;
mod joint_lm_math;
mod measure;
mod metric;
mod network;
mod network_chains;
mod parallel_stroke;
mod parallel_stroke_geom;
mod parameter;
mod pdas;
#[cfg(test)]
mod perf_tests;
#[cfg(test)]
mod phase12_tests;
#[cfg(test)]
mod phase13_tests;
mod raster_probe;
mod raster_refine;
mod refine;
mod refine_init;
mod report;
mod rounded_rect;
mod simvc;
mod simvc_guard;
#[cfg(test)]
mod stage2_tests;
mod symmetry_snap;
mod symmetry_snap_axis;
#[cfg(test)]
mod tests;
mod vec2;

pub use bezigon_opt::fit_and_optimize_graph;
pub use error::FitError;
pub use graph_fit::fit_graph;
pub use raster_refine::refine_paths_against_raster;

use kurva_types::{FitQualityReport, SimplifiedPolyline, VectorPath};

/// Fit every polyline into a `VectorPath` of cubic segments with shared-edge
/// memoization across adjacent regions.
pub fn fit_polylines(
    polylines: &[SimplifiedPolyline],
    error_threshold: f64,
) -> Result<Vec<VectorPath>, FitError> {
    if !error_threshold.is_finite() || error_threshold <= 0.0 {
        return Err(FitError::InvalidThreshold(error_threshold));
    }
    for (index, polyline) in polylines.iter().enumerate() {
        if polyline.points.len() < 2 {
            let points = polyline.points.len();
            return Err(FitError::DegeneratePolyline { index, points });
        }
    }
    network::fit_network(polylines, error_threshold)
}

/// Fit every polyline and return an additive [`FitQualityReport`] for closed-loop orchestration.
pub fn fit_polylines_with_report(
    polylines: &[SimplifiedPolyline],
    error_threshold: f64,
) -> Result<(Vec<VectorPath>, FitQualityReport), FitError> {
    let paths = fit_polylines(polylines, error_threshold)?;
    let report = report::build_quality_report(polylines, &paths);
    Ok((paths, report))
}
