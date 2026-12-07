//! End-to-end 6-metric Pareto report runner and regression gate.

use std::collections::BTreeMap;
use std::time::Instant;

use kurva_color::{QuantizeOptions, DEFAULT_AUTO_MAX_COLORS};
use serde::{Deserialize, Serialize};

use crate::corpus::{generate_corpus, CorpusCase};
use crate::metrics::{compute_metrics, CaseMetrics};
use crate::EvalError;

/// Aggregated 6-metric + resource summary for one corpus category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategorySummary {
    pub cases: usize,
    pub vis_rmse: f64,
    pub oklab_de95: f64,
    pub segments: usize,
    pub svg_kb: f64,
    pub self_intersections: usize,
    pub latency_ms: f64,
    pub peak_rss_mib: f64,
    #[serde(default)]
    pub pareto_5d: Option<crate::pareto_report::CategorySummary5D>,
}

/// Deterministic JSON evaluation report across all 8 corpus categories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub schema_version: u32,
    pub quick: bool,
    pub categories: BTreeMap<String, CategorySummary>,
}

/// Runs the full `kurva` pipeline on a single corpus case and returns its metrics.
pub fn evaluate_case(case: &CorpusCase) -> Result<CaseMetrics, EvalError> {
    let start = Instant::now();
    let opts = QuantizeOptions {
        max_colors: DEFAULT_AUTO_MAX_COLORS,
        auto_colors: true,
    };
    let mut qres =
        kurva_color::quantize_rgba(&case.image.data, case.image.width, case.image.height, opts)
            .map_err(|e| EvalError::PipelineFailure {
                stage: "kurva-color",
                message: e.to_string(),
            })?;
    let graph = match qres.diagnostics.profile {
        kurva_color::ArtworkProfile::PixelArt => kurva_contour::extract_pixel_art_vector_graph(
            &qres.raster,
            qres.diagnostics.pixel_upscale_factor,
        )
        .map_err(|e| EvalError::PipelineFailure {
            stage: "kurva-contour",
            message: e.to_string(),
        })?,
        kurva_color::ArtworkProfile::LineArtSketch => {
            let (w, h) = (qres.raster.width, qres.raster.height);
            let rgb: Vec<u8> = qres
                .rgba_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let mask =
                kurva_color::binarize_adaptive_bradley_roth(&rgb, w, h, 15, 12.0).map_err(|e| {
                    EvalError::PipelineFailure {
                        stage: "kurva-color",
                        message: e.to_string(),
                    }
                })?;
            let (ink, bg) = kurva_color::estimate_ink_and_bg_colors(&rgb, &mask);
            kurva_contour::extract_centerline_vector_graph(&mask, w, h, ink, Some(bg)).map_err(
                |e| EvalError::PipelineFailure {
                    stage: "kurva-contour",
                    message: e.to_string(),
                },
            )?
        }
        kurva_color::ArtworkProfile::GradientArtwork | kurva_color::ArtworkProfile::PhotoVector => {
            let (max_reg, thresh) = match qres.diagnostics.profile {
                kurva_color::ArtworkProfile::GradientArtwork => (64, 0.035),
                _ => (120, 0.025),
            };
            qres.raster = kurva_color::segment_edge_aware_watershed(
                &qres.rgba_bytes,
                qres.raster.width,
                qres.raster.height,
                max_reg,
                thresh,
            )
            .map_err(|e| EvalError::PipelineFailure {
                stage: "kurva-color",
                message: e.to_string(),
            })?;
            kurva_contour::extract_vector_graph(&qres.raster).map_err(|e| {
                EvalError::PipelineFailure {
                    stage: "kurva-contour",
                    message: e.to_string(),
                }
            })?
        }
        _ => kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
            .map_err(|e| EvalError::PipelineFailure {
                stage: "kurva-contour",
                message: e.to_string(),
            })?,
    };
    let mut simplified = kurva_poly::simplify_graph(
        &graph,
        qres.auto_tuning.epsilon,
        qres.auto_tuning.corner_threshold,
    )
    .map_err(|e| EvalError::PipelineFailure {
        stage: "kurva-poly",
        message: e.to_string(),
    })?;
    simplified.adaptive_mvc_lambda = Some(f64::from(qres.diagnostics.adaptive_mvc_lambda));
    simplified.estimated_qf = Some(f64::from(qres.diagnostics.estimated_qf));
    let mut fitted = if qres.diagnostics.profile == kurva_color::ArtworkProfile::GradientArtwork {
        kurva_fit::fit_graph(&simplified, qres.auto_tuning.error_threshold).map_err(|e| {
            EvalError::PipelineFailure {
                stage: "kurva-fit",
                message: e.to_string(),
            }
        })?
    } else {
        kurva_fit::fit_and_optimize_graph(
            &simplified,
            &qres.raster,
            Some(&qres.rgba_bytes),
            qres.auto_tuning.error_threshold,
        )
        .map_err(|e| EvalError::PipelineFailure {
            stage: "kurva-fit",
            message: e.to_string(),
        })?
        .0
    };
    if matches!(
        qres.diagnostics.profile,
        kurva_color::ArtworkProfile::GradientArtwork
            | kurva_color::ArtworkProfile::DetailedIllustration
            | kurva_color::ArtworkProfile::PhotoVector
    ) {
        kurva_color::fit_graph_gradients(
            &mut fitted,
            &qres.rgba_bytes,
            qres.raster.width,
            qres.raster.height,
        );
    }
    if qres.diagnostics.has_transparency {
        let mut opaque_counts = vec![0usize; qres.raster.palette.len()];
        let mut total_counts = vec![0usize; qres.raster.palette.len()];
        for (&cid, rgba) in qres
            .raster
            .indices
            .iter()
            .zip(qres.rgba_bytes.as_chunks::<4>().0)
        {
            if let Some(tc) = total_counts.get_mut(cid as usize) {
                *tc += 1;
            }
            if rgba[3] >= 128 {
                if let Some(oc) = opaque_counts.get_mut(cid as usize) {
                    *oc += 1;
                }
            }
        }
        fitted.regions.retain(|r| {
            qres.raster
                .palette
                .iter()
                .position(|&c| c == r.color)
                .is_none_or(|pid| opaque_counts[pid] * 2 >= total_counts[pid])
        });
    }
    let svg = kurva_svg::render_svg_graph_with_precision(&fitted, qres.auto_tuning.precision)
        .map_err(|e| EvalError::PipelineFailure {
            stage: "kurva-svg",
            message: e.to_string(),
        })?;
    let paths = fitted.to_vector_paths();
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

    let rendered = crate::rasterizer::rasterize_graph(
        &fitted,
        case.image.width,
        case.image.height,
        !qres.diagnostics.has_transparency,
    )?;

    let mut case_metrics = compute_metrics(&case.image, &rendered, &paths, svg.len(), latency_ms);
    let corner_tan = crate::pareto_report::eval_synthetic_corner_suite();
    case_metrics.pareto_5d = Some(crate::pareto_gate::compute_pareto_5d(
        &case.image,
        &rendered,
        &fitted,
        &paths,
        svg.len(),
        corner_tan,
    ));
    Ok(case_metrics)
}

/// Evaluates the Golden Corpus (`8` cases if `quick`, `48` cases if full).
pub fn run_corpus_eval(quick: bool) -> Result<EvalReport, EvalError> {
    let cases = generate_corpus(quick);
    let mut grouped: BTreeMap<String, Vec<CaseMetrics>> = BTreeMap::new();
    for case in &cases {
        let m = evaluate_case(case)?;
        grouped
            .entry(case.category.name().to_string())
            .or_default()
            .push(m);
    }

    let mut categories = BTreeMap::new();
    for (name, list) in grouped {
        let n = list.len().max(1) as f64;
        let vis_rmse = list.iter().map(|m| m.vis_rmse).sum::<f64>() / n;
        let oklab_de95 = list.iter().map(|m| m.oklab_de95).sum::<f64>() / n;
        let segments: usize = list.iter().map(|m| m.segment_count).sum();
        let svg_kb = (list.iter().map(|m| m.svg_bytes).sum::<usize>() as f64) / 1024.0;
        let self_intersections: usize = list.iter().map(|m| m.self_intersections).sum();
        let latency_ms = list.iter().map(|m| m.latency_ms).sum::<f64>() / n;
        let peak_rss_kib = list.iter().map(|m| m.peak_rss_kib).max().unwrap_or(0);
        let pareto_5d = crate::pareto_report::aggregate_pareto_5d(&list);
        categories.insert(
            name,
            CategorySummary {
                cases: list.len(),
                vis_rmse,
                oklab_de95,
                segments,
                svg_kb,
                self_intersections,
                latency_ms,
                peak_rss_mib: peak_rss_kib as f64 / 1024.0,
                pareto_5d,
            },
        );
    }

    Ok(EvalReport {
        schema_version: 1,
        quick,
        categories,
    })
}

/// Prints the 8-category 6-metric and 5D Artist-Grade Pareto summary tables to stdout.
pub fn print_summary_table(report: &EvalReport) {
    println!(
        "{:<24} {:>8} {:>10} {:>9} {:>8} {:>7} {:>10} {:>9}",
        "Category", "visRMSE", "Oklab dE95", "Segments", "SVG KB", "SelfX", "Lat(ms)", "RSS(MiB)"
    );
    println!("{}", "-".repeat(92));
    for (name, c) in &report.categories {
        println!(
            "{:<24} {:>8.3} {:>10.5} {:>9} {:>8.2} {:>7} {:>10.2} {:>9.2}",
            name,
            c.vis_rmse,
            c.oklab_de95,
            c.segments,
            c.svg_kb,
            c.self_intersections,
            c.latency_ms,
            c.peak_rss_mib
        );
    }
    crate::pareto_report::print_pareto_5d_table(report);
}

/// Compares `current` against `baseline`; returns `true` iff every category passes
/// the `<= 2.0%` `Oklab dE95` and 5D Pareto non-regression gates.
pub fn compare_reports(baseline: &EvalReport, current: &EvalReport) -> bool {
    crate::pareto_report::compare_reports_5d(baseline, current)
}
