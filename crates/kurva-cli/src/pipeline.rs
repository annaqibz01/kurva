//! End-to-end vectorization: RGBA/auto analysis -> VectorGraph -> simplify -> fit -> SVG.

use std::fs::{self, File};
use std::io::{BufWriter, Write};

use anyhow::{Context, Result};
use kurva_color::{QuantizeOptions, QuantizedResult, DEFAULT_AUTO_MAX_COLORS};
use kurva_types::{FitQualityReport, VectorGraph};

use crate::args::CliConfig;
use crate::stats::{self, PipelineSummary, RunStats, Stopwatch};
use crate::visual_critic::{self, VisualEval};

const VIS_RMSE_BUDGET: f64 = 0.045;
const MAX_RESIDUAL_BUDGET: f64 = 0.35;

struct StageParams {
    epsilon: f64,
    corner: f64,
    error: f64,
    precision: u32,
}

/// Execute every pipeline stage in order and write the SVG document.
pub fn run(config: &CliConfig) -> Result<()> {
    let mut watch = Stopwatch::start();
    let mut stats = RunStats::default();

    let bytes = fs::read(&config.input).with_context(|| {
        format!(
            "[ERROR] Failed to read input file: {}",
            config.input.display()
        )
    })?;
    stats::log_input(config.verbosity, &config.input, bytes.len());

    let quant_opts = QuantizeOptions {
        max_colors: config.colors.unwrap_or(DEFAULT_AUTO_MAX_COLORS),
        auto_colors: config.is_auto() && config.colors.is_none(),
    };
    let mut qres = kurva_color::load_and_quantize_rgba(&bytes, quant_opts)
        .context("[ERROR] Color quantization failed")?;
    drop(bytes);
    stats.times.color = watch.lap();

    let mut params = StageParams {
        epsilon: config.epsilon.unwrap_or(qres.auto_tuning.epsilon),
        corner: config
            .corner_threshold
            .unwrap_or(qres.auto_tuning.corner_threshold),
        error: config
            .error_threshold
            .unwrap_or(qres.auto_tuning.error_threshold),
        precision: config.precision.unwrap_or(qres.auto_tuning.precision),
    };

    let mut graph = match qres.diagnostics.profile {
        kurva_color::ArtworkProfile::PixelArt => kurva_contour::extract_pixel_art_vector_graph(
            &qres.raster,
            qres.diagnostics.pixel_upscale_factor,
        )
        .context("[ERROR] Pixel-art grid extraction failed")?,
        kurva_color::ArtworkProfile::LineArtSketch => {
            let (w, h) = (qres.raster.width, qres.raster.height);
            let rgb: Vec<u8> = qres
                .rgba_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let mask = kurva_color::binarize_adaptive_bradley_roth(&rgb, w, h, 15, 12.0)
                .context("[ERROR] Bradley-Roth thresholding failed")?;
            let (ink, bg) = kurva_color::estimate_ink_and_bg_colors(&rgb, &mask);
            kurva_contour::extract_centerline_vector_graph(&mask, w, h, ink, Some(bg))
                .context("[ERROR] Centerline extraction failed")?
        }
        kurva_color::ArtworkProfile::GradientArtwork | kurva_color::ArtworkProfile::PhotoVector => {
            let (max_reg, thresh) = match qres.diagnostics.profile {
                kurva_color::ArtworkProfile::GradientArtwork => (64, 0.035),
                _ => (120, 0.025),
            };
            let ws = kurva_color::segment_edge_aware_watershed(
                &qres.rgba_bytes,
                qres.raster.width,
                qres.raster.height,
                max_reg,
                thresh,
            )
            .context("[ERROR] Edge-aware watershed failed")?;
            qres.raster = ws;
            kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
                .context("[ERROR] VectorGraph contour extraction failed")?
        }
        _ => kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
            .context("[ERROR] VectorGraph contour extraction failed")?,
    };
    stats.times.contour = watch.lap();

    let mut simplified = kurva_poly::simplify_graph(&graph, params.epsilon, params.corner)
        .context("[ERROR] VectorGraph simplification failed")?;
    simplified.adaptive_mvc_lambda = Some(f64::from(qres.diagnostics.adaptive_mvc_lambda));
    simplified.estimated_qf = Some(f64::from(qres.diagnostics.estimated_qf));
    stats.times.poly = watch.lap();

    let mut fitted = kurva_fit::fit_and_optimize_graph(
        &simplified,
        &qres.raster,
        Some(&qres.rgba_bytes),
        params.error,
    )
    .context("[ERROR] VectorGraph curve fitting failed")?
    .0;
    maybe_fit_gradients(qres.diagnostics.profile, &mut fitted, &qres);
    stats.times.fit = watch.lap();

    let (report, eval) = visual_critic::build_graph_report(&fitted, &qres.rgba_bytes);
    let (final_graph, _retried) = apply_critic_loop(
        config,
        &mut params,
        &report,
        eval,
        &mut qres,
        &mut graph,
        &mut simplified,
        &mut fitted,
        &mut stats,
        &mut watch,
    )?;

    write_svg_output(config, final_graph, &qres, params.precision)?;
    stats.times.svg = watch.lap();
    stats.times.total = watch.total();

    let paths = final_graph.to_vector_paths();
    let mode = config.preset.map_or("auto", |p| p.name());
    stats.populate(PipelineSummary {
        qres: &qres,
        contours: final_graph.regions.len(),
        polylines: &[],
        paths: &paths,
        output: &config.output,
        mode,
        resolved_tuning: (
            params.epsilon,
            params.corner,
            params.error,
            params.precision,
        ),
    });
    stats.report(config.verbosity, &config.input, &config.output);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_critic_loop<'a>(
    config: &CliConfig,
    params: &mut StageParams,
    report: &FitQualityReport,
    eval: VisualEval,
    qres: &mut QuantizedResult,
    graph: &mut VectorGraph,
    simplified: &mut VectorGraph,
    fitted: &'a mut VectorGraph,
    stats: &mut RunStats,
    watch: &mut Stopwatch,
) -> Result<(&'a VectorGraph, bool)> {
    let mut retried = false;
    if qres.diagnostics.profile == kurva_color::ArtworkProfile::PixelArt {
        return Ok((fitted, false));
    }
    if config.is_auto() {
        if !report.flagged_sliver_colors.is_empty() && config.colors.is_none() {
            let dropped = kurva_color::reassign_halo_slivers(
                &mut qres.raster,
                &qres.rgba_bytes,
                &report.flagged_sliver_colors,
            );
            if !dropped.is_empty() {
                *graph =
                    kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
                        .context("[ERROR] VectorGraph extraction failed on critic retry")?;
                stats.times.contour += watch.lap();
                *simplified = kurva_poly::simplify_graph(graph, params.epsilon, params.corner)
                    .context("[ERROR] VectorGraph simplification failed on critic retry")?;
                stats.times.poly += watch.lap();
                let (opt, _) = kurva_fit::fit_and_optimize_graph(
                    simplified,
                    &qres.raster,
                    Some(&qres.rgba_bytes),
                    params.error,
                )
                .context("[ERROR] VectorGraph fitting failed on critic retry")?;
                *fitted = opt;
                maybe_fit_gradients(qres.diagnostics.profile, fitted, qres);
                stats.times.fit += watch.lap();
                retried = true;
            }
        }
        if !retried
            && config.epsilon.is_none()
            && config.error_threshold.is_none()
            && (eval.vis_rmse > VIS_RMSE_BUDGET || eval.max_residual > MAX_RESIDUAL_BUDGET)
        {
            params.epsilon = (params.epsilon * 0.7).max(0.15);
            params.error = (params.error * 0.7).max(0.08);
            *simplified = kurva_poly::simplify_graph(graph, params.epsilon, params.corner)
                .context("[ERROR] VectorGraph simplification failed on visRMSE retry")?;
            stats.times.poly += watch.lap();
            let (opt, _) = kurva_fit::fit_and_optimize_graph(
                simplified,
                &qres.raster,
                Some(&qres.rgba_bytes),
                params.error,
            )
            .context("[ERROR] VectorGraph fitting failed on visRMSE retry")?;
            *fitted = opt;
            maybe_fit_gradients(qres.diagnostics.profile, fitted, qres);
            stats.times.fit += watch.lap();
            retried = true;
        }
    }
    Ok((fitted, retried))
}

fn maybe_fit_gradients(
    profile: kurva_color::ArtworkProfile,
    graph: &mut VectorGraph,
    qres: &QuantizedResult,
) {
    if matches!(
        profile,
        kurva_color::ArtworkProfile::GradientArtwork
            | kurva_color::ArtworkProfile::DetailedIllustration
            | kurva_color::ArtworkProfile::PhotoVector
    ) {
        kurva_color::fit_graph_gradients(
            graph,
            &qres.rgba_bytes,
            qres.raster.width,
            qres.raster.height,
        );
    }
}

fn write_svg_output(
    config: &CliConfig,
    graph: &VectorGraph,
    qres: &QuantizedResult,
    precision: u32,
) -> Result<()> {
    let file = File::create(&config.output).with_context(|| {
        format!(
            "[ERROR] Failed to create output file: {}",
            config.output.display()
        )
    })?;
    let mut writer = BufWriter::new(file);
    match config.format {
        kurva_export::ExportFormat::Svg => {
            let export_opts = kurva_types::SvgExportOptions {
                scale: precision,
                allow_underlay: !qres.diagnostics.has_transparency,
                stacking: config.stacking,
                gap_filler: config.gap_filler,
                group_by: config.group_by,
                draw_style: config.draw_style,
            };
            kurva_svg::write_svg_graph_with_export_options(&mut writer, graph, &export_opts)
                .context("[ERROR] SVG rendering failed")?;
        }
        kurva_export::ExportFormat::Dxf => {
            let dxf = kurva_export::render_dxf(graph, kurva_export::DxfVersion::R2000)
                .context("[ERROR] DXF rendering failed")?;
            writer.write_all(dxf.as_bytes())?;
        }
        kurva_export::ExportFormat::Pdf => {
            let pdf = kurva_export::render_pdf(graph).context("[ERROR] PDF rendering failed")?;
            writer.write_all(&pdf)?;
        }
        kurva_export::ExportFormat::Eps => {
            let eps = kurva_export::render_eps(graph).context("[ERROR] EPS rendering failed")?;
            writer.write_all(eps.as_bytes())?;
        }
    }
    writer.flush().with_context(|| {
        format!(
            "[ERROR] Failed to flush output file: {}",
            config.output.display()
        )
    })?;
    Ok(())
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
