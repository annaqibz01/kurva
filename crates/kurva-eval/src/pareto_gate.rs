//! 5-Dimensional Pareto Gate enforcing non-regression across visual fidelity,
//! artist smoothness, editability, corner/tangent precision, and topology integrity.

use kurva_types::{VectorGraph, VectorPath};
use serde::{Deserialize, Serialize};

use crate::pareto_metrics::{
    compute_editability_metrics, compute_smoothness_metrics, compute_vis_rmse_and_ssim,
};
pub use crate::pareto_precision::compute_corner_tangent_precision;
use crate::pareto_topo::compute_topology_metrics;
use crate::RgbaImage;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoMetrics5D {
    // 1. Visual & Perceptual Fidelity
    pub vis_rmse: f64,
    pub ssim: f64,
    // 2. Artist Smoothness
    pub si_mvc_energy: f64,
    pub max_dkappa_ds: f64,
    // 3. Lightweight Editability
    pub total_anchor_count: usize,
    pub total_path_segments: usize,
    pub extrema_compliance_pct: f64,
    pub true_primitive_ratio: f64,
    pub svg_bytes: usize,
    // 4. Corner & Tangent Precision
    pub mean_tangent_angle_error_deg: f64,
    pub corner_c0_f1: f64,
    // 5. Watertight Topology Integrity
    pub delta_beta_0: isize,
    pub delta_beta_1: isize,
    pub cl_dice: f64,
    pub self_intersections: usize,
    pub twin_gaps: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParetoTolerances {
    pub max_vis_rmse_regression_pct: f64,
    pub max_ssim_drop: f64,
    pub max_si_mvc_regression_pct: f64,
    pub max_segment_growth_pct: f64,
    pub max_extrema_drop_pct: f64,
    pub max_tangent_err_deg: f64,
    pub min_corner_f1: f64,
    pub min_cl_dice: f64,
}

impl Default for ParetoTolerances {
    fn default() -> Self {
        Self {
            max_vis_rmse_regression_pct: 2.0,
            max_ssim_drop: 0.01,
            max_si_mvc_regression_pct: 5.0,
            max_segment_growth_pct: 5.0,
            max_extrema_drop_pct: 2.0,
            max_tangent_err_deg: 5.0,
            min_corner_f1: 0.85,
            min_cl_dice: 0.90,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParetoGateResult {
    pub passed: bool,
    pub failures: Vec<String>,
}

/// Computes all 5 dimensions for a vectorized `VectorGraph`.
pub fn compute_pareto_5d(
    reference: &RgbaImage,
    rendered: &RgbaImage,
    graph: &VectorGraph,
    paths: &[VectorPath],
    svg_bytes: usize,
    corner_tangent: (f64, f64),
) -> ParetoMetrics5D {
    let (vis_rmse, ssim) = compute_vis_rmse_and_ssim(reference, rendered);
    let (si_mvc_energy, max_dkappa_ds) = compute_smoothness_metrics(paths);
    let (
        total_anchor_count,
        total_path_segments,
        extrema_compliance_pct,
        true_primitive_ratio,
        svg_bytes,
    ) = compute_editability_metrics(graph, svg_bytes);
    let (delta_beta_0, delta_beta_1, cl_dice, self_intersections, twin_gaps) =
        compute_topology_metrics(reference, rendered, graph, paths);
    ParetoMetrics5D {
        vis_rmse,
        ssim,
        si_mvc_energy,
        max_dkappa_ds,
        total_anchor_count,
        total_path_segments,
        extrema_compliance_pct,
        true_primitive_ratio,
        svg_bytes,
        mean_tangent_angle_error_deg: corner_tangent.0,
        corner_c0_f1: corner_tangent.1,
        delta_beta_0,
        delta_beta_1,
        cl_dice,
        self_intersections,
        twin_gaps,
    }
}

/// Enforces non-regression across all 5 Pareto dimensions.
pub fn evaluate_pareto_gate(
    baseline: &ParetoMetrics5D,
    current: &ParetoMetrics5D,
    tol: &ParetoTolerances,
) -> ParetoGateResult {
    let mut failures = Vec::new();
    let pct = |b: f64, c: f64| {
        if b.abs() <= 1.0e-12 {
            0.0
        } else {
            ((c - b) / b) * 100.0
        }
    };

    if pct(baseline.vis_rmse, current.vis_rmse) > tol.max_vis_rmse_regression_pct {
        failures.push(format!(
            "visRMSE regressed: {:.4} -> {:.4}",
            baseline.vis_rmse, current.vis_rmse
        ));
    }
    if baseline.ssim - current.ssim > tol.max_ssim_drop {
        failures.push(format!(
            "SSIM dropped: {:.4} -> {:.4}",
            baseline.ssim, current.ssim
        ));
    }
    if pct(baseline.si_mvc_energy, current.si_mvc_energy) > tol.max_si_mvc_regression_pct {
        failures.push(format!(
            "SI-MVC regressed: {:.3} -> {:.3}",
            baseline.si_mvc_energy, current.si_mvc_energy
        ));
    }
    if pct(
        baseline.total_path_segments as f64,
        current.total_path_segments as f64,
    ) > tol.max_segment_growth_pct
    {
        failures.push(format!(
            "segments grew: {} -> {}",
            baseline.total_path_segments, current.total_path_segments
        ));
    }
    if baseline.extrema_compliance_pct - current.extrema_compliance_pct > tol.max_extrema_drop_pct {
        failures.push(format!(
            "extrema compliance dropped: {:.1}% -> {:.1}%",
            baseline.extrema_compliance_pct, current.extrema_compliance_pct
        ));
    }
    if current.mean_tangent_angle_error_deg > tol.max_tangent_err_deg {
        failures.push(format!(
            "tangent angle error {:.2} deg > {:.2}",
            current.mean_tangent_angle_error_deg, tol.max_tangent_err_deg
        ));
    }
    if current.corner_c0_f1 < tol.min_corner_f1 {
        failures.push(format!(
            "corner C0 F1 {:.3} < {:.3}",
            current.corner_c0_f1, tol.min_corner_f1
        ));
    }
    if current.delta_beta_0 > baseline.delta_beta_0 || current.delta_beta_1 > baseline.delta_beta_1
    {
        failures.push(format!(
            "Betti delta regressed: db0={} db1={}",
            current.delta_beta_0, current.delta_beta_1
        ));
    }
    if current.cl_dice < tol.min_cl_dice {
        failures.push(format!(
            "clDice {:.3} < {:.3}",
            current.cl_dice, tol.min_cl_dice
        ));
    }
    if current.self_intersections != 0 {
        failures.push(format!(
            "self_intersections = {} (must be 0)",
            current.self_intersections
        ));
    }
    if current.twin_gaps != 0 {
        failures.push(format!("twin_gaps = {} (must be 0)", current.twin_gaps));
    }
    ParetoGateResult {
        passed: failures.is_empty(),
        failures,
    }
}
