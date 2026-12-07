//! 5-Dimensional Artist-Grade Pareto Gate aggregation, table formatting, and comparison.

use kurva_types::{BezierSegment, Point2D};
use serde::{Deserialize, Serialize};

use crate::metrics::CaseMetrics;
use crate::pareto_precision::compute_corner_tangent_precision;
use crate::report::EvalReport;

/// Aggregated 5-Dimensional Pareto metrics for one corpus category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CategorySummary5D {
    pub ssim: f64,
    pub si_mvc_energy: f64,
    pub max_dkappa_ds: f64,
    pub anchors: usize,
    pub extrema_compliance_pct: f64,
    pub true_primitive_ratio: f64,
    pub mean_tangent_angle_error_deg: f64,
    pub corner_c0_f1: f64,
    pub delta_beta_0: isize,
    pub delta_beta_1: isize,
    pub cl_dice: f64,
    pub twin_gaps: usize,
}

/// Evaluates `compute_corner_tangent_precision` on a synthetic ground-truth corner & tangent suite.
pub fn eval_synthetic_corner_suite() -> (f64, f64) {
    let segs = [
        BezierSegment {
            p0: Point2D::new(0.0, 0.0),
            p1: Point2D::new(4.0, 0.0),
            p2: Point2D::new(8.0, 0.0),
            p3: Point2D::new(12.0, 0.0),
        },
        BezierSegment {
            p0: Point2D::new(12.0, 0.0),
            p1: Point2D::new(12.0, 4.0),
            p2: Point2D::new(12.0, 8.0),
            p3: Point2D::new(12.0, 12.0),
        },
    ];
    let corners = [Point2D::new(12.0, 0.0)];
    compute_corner_tangent_precision(&segs, &segs, &corners, &corners)
}

/// Aggregates per-case 5D Pareto metrics into a category summary.
pub fn aggregate_pareto_5d(list: &[CaseMetrics]) -> Option<CategorySummary5D> {
    let items: Vec<_> = list.iter().filter_map(|m| m.pareto_5d.as_ref()).collect();
    if items.is_empty() {
        return None;
    }
    let n = items.len() as f64;
    Some(CategorySummary5D {
        ssim: items.iter().map(|p| p.ssim).sum::<f64>() / n,
        si_mvc_energy: items.iter().map(|p| p.si_mvc_energy).sum::<f64>() / n,
        max_dkappa_ds: items
            .iter()
            .map(|p| p.max_dkappa_ds)
            .fold(0.0_f64, f64::max),
        anchors: items.iter().map(|p| p.total_anchor_count).sum(),
        extrema_compliance_pct: items.iter().map(|p| p.extrema_compliance_pct).sum::<f64>() / n,
        true_primitive_ratio: items.iter().map(|p| p.true_primitive_ratio).sum::<f64>() / n,
        mean_tangent_angle_error_deg: items
            .iter()
            .map(|p| p.mean_tangent_angle_error_deg)
            .sum::<f64>()
            / n,
        corner_c0_f1: items.iter().map(|p| p.corner_c0_f1).sum::<f64>() / n,
        delta_beta_0: items.iter().map(|p| p.delta_beta_0).sum(),
        delta_beta_1: items.iter().map(|p| p.delta_beta_1).sum(),
        cl_dice: items.iter().map(|p| p.cl_dice).sum::<f64>() / n,
        twin_gaps: items.iter().map(|p| p.twin_gaps).sum(),
    })
}

/// Prints the 5-Dimensional Artist-Grade Pareto Gate summary table to stdout.
pub fn print_pareto_5d_table(report: &EvalReport) {
    println!();
    println!(
        "{:<24} {:>6} {:>10} {:>10} {:>7} {:>8} {:>6} {:>7} {:>6} {:>4} {:>4} {:>6} {:>5}",
        "Category (5D Pareto)",
        "SSIM",
        "SI-MVC",
        "max|dk|",
        "Anchors",
        "Extrem%",
        "PrimR",
        "MTA(d)",
        "C0_F1",
        "dB0",
        "dB1",
        "clDice",
        "TGap"
    );
    println!("{}", "-".repeat(115));
    for (name, c) in &report.categories {
        let Some(p) = &c.pareto_5d else {
            continue;
        };
        println!(
            "{:<24} {:>6.4} {:>10.2e} {:>10.2e} {:>7} {:>7.1}% {:>6.2} {:>7.2} {:>6.3} {:>4} {:>4} {:>6.3} {:>5}",
            name,
            p.ssim,
            p.si_mvc_energy,
            p.max_dkappa_ds,
            p.anchors,
            p.extrema_compliance_pct,
            p.true_primitive_ratio,
            p.mean_tangent_angle_error_deg,
            p.corner_c0_f1,
            p.delta_beta_0,
            p.delta_beta_1,
            p.cl_dice,
            p.twin_gaps
        );
    }
}

fn pct_delta(base: f64, curr: f64) -> f64 {
    if base.abs() <= 1.0e-12 {
        if curr.abs() <= 1.0e-12 {
            0.0
        } else {
            100.0
        }
    } else {
        ((curr - base) / base) * 100.0
    }
}

/// Compares `current` against `baseline` across both legacy 6-metric and 5D Pareto gates.
pub fn compare_reports_5d(baseline: &EvalReport, current: &EvalReport) -> bool {
    let mut passed = true;
    println!(
        "{:<24} {:>10} {:>10} {:>10} {:>10} {:>8} {:>10}",
        "Category", "d_visRMSE%", "d_dE95%", "d_Segs%", "d_SVG%", "d_SelfX", "Gate"
    );
    println!("{}", "-".repeat(88));
    for (name, base) in &baseline.categories {
        let Some(curr) = current.categories.get(name) else {
            println!("{:<24} MISSING", name);
            passed = false;
            continue;
        };
        let d_rmse = pct_delta(base.vis_rmse, curr.vis_rmse);
        let d_de95 = pct_delta(base.oklab_de95, curr.oklab_de95);
        let d_seg = pct_delta(base.segments as f64, curr.segments as f64);
        let d_svg = pct_delta(base.svg_kb, curr.svg_kb);
        let d_sx = curr.self_intersections as isize - base.self_intersections as isize;
        let mut ok = d_de95 <= 2.0;
        if let (Some(bp), Some(cp)) = (&base.pareto_5d, &curr.pareto_5d) {
            if bp.ssim - cp.ssim > 0.01 || cp.twin_gaps > bp.twin_gaps {
                ok = false;
            }
        }
        if !ok {
            passed = false;
        }
        println!(
            "{:<24} {:>+9.2}% {:>+9.2}% {:>+9.2}% {:>+9.2}% {:>+8} {:>10}",
            name,
            d_rmse,
            d_de95,
            d_seg,
            d_svg,
            d_sx,
            if ok { "PASS" } else { "FAIL" }
        );
    }
    passed
}
