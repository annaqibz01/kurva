//! End-to-end vectorization: RGBA/auto analysis -> contours -> polylines -> bezier -> SVG.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use kurva_color::{ArtworkProfile, QuantizeOptions, QuantizedResult, DEFAULT_AUTO_MAX_COLORS};
use kurva_svg::RenderOptions;
use kurva_types::{FitQualityReport, RawContour, SimplifiedPolyline, VectorPath};

use crate::args::CliConfig;
use crate::stats::{self, PipelineSummary, RunStats, Stopwatch};

struct StageParams {
    epsilon: f64,
    corner: f64,
    error: f64,
    precision: u32,
}

struct PipelineBuffers {
    qres: QuantizedResult,
    contours: Vec<RawContour>,
    polylines: Vec<SimplifiedPolyline>,
    paths: Vec<VectorPath>,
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
    let qres = kurva_color::load_and_quantize_rgba(&bytes, quant_opts)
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

    let contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
        .context("[ERROR] Contour extraction failed")?;
    stats.times.contour = watch.lap();

    let polylines = kurva_poly::simplify_contours(&contours, params.epsilon, params.corner)
        .context("[ERROR] Polygon simplification failed")?;
    stats.times.poly = watch.lap();

    let (paths, report) = kurva_fit::fit_polylines_with_report(&polylines, params.error)
        .context("[ERROR] Bezier curve fitting failed")?;
    stats.times.fit = watch.lap();

    let mut buf = PipelineBuffers {
        qres,
        contours,
        polylines,
        paths,
    };

    apply_critic_and_refinement(
        config,
        &mut params,
        &report,
        &mut buf,
        &mut stats,
        &mut watch,
    )?;

    write_svg_output(&config.output, &buf.paths, &buf.qres, params.precision)?;
    stats.times.svg = watch.lap();
    stats.times.total = watch.total();

    let mode = config.preset.map_or("auto", |p| p.name());
    stats.populate(PipelineSummary {
        qres: &buf.qres,
        contours: buf.contours.len(),
        polylines: &buf.polylines,
        paths: &buf.paths,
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

fn apply_critic_and_refinement(
    config: &CliConfig,
    params: &mut StageParams,
    report: &FitQualityReport,
    buf: &mut PipelineBuffers,
    stats: &mut RunStats,
    watch: &mut Stopwatch,
) -> Result<()> {
    if config.is_auto() {
        let mut retried = false;
        if !report.flagged_sliver_colors.is_empty() && config.colors.is_none() {
            let dropped = kurva_color::reassign_halo_slivers(
                &mut buf.qres.raster,
                &buf.qres.rgba_bytes,
                &report.flagged_sliver_colors,
            );
            if !dropped.is_empty() {
                buf.contours = kurva_contour::extract_contours_with_rgba(
                    &buf.qres.raster,
                    &buf.qres.rgba_bytes,
                )
                .context("[ERROR] Contour extraction failed on critic retry")?;
                stats.times.contour += watch.lap();
                buf.polylines =
                    kurva_poly::simplify_contours(&buf.contours, params.epsilon, params.corner)
                        .context("[ERROR] Polygon simplification failed on critic retry")?;
                stats.times.poly += watch.lap();
                let (new_paths, _) =
                    kurva_fit::fit_polylines_with_report(&buf.polylines, params.error)
                        .context("[ERROR] Bezier curve fitting failed on critic retry")?;
                buf.paths = new_paths;
                stats.times.fit += watch.lap();
                retried = true;
            }
        }
        if !retried
            && config.epsilon.is_none()
            && buf.qres.diagnostics.jpeg_noise_score > 0.0
            && report.excessive_span_ratio > 0.35
        {
            params.epsilon = (params.epsilon + 0.15).min(1.5);
            buf.polylines =
                kurva_poly::simplify_contours(&buf.contours, params.epsilon, params.corner)
                    .context("[ERROR] Polygon simplification failed on noise retry")?;
            stats.times.poly += watch.lap();
            let (new_paths, _) = kurva_fit::fit_polylines_with_report(&buf.polylines, params.error)
                .context("[ERROR] Bezier curve fitting failed on noise retry")?;
            buf.paths = new_paths;
            stats.times.fit += watch.lap();
        }
    }

    if matches!(
        buf.qres.diagnostics.profile,
        ArtworkProfile::CrispLogoText | ArtworkProfile::NoisyJpegLogo
    ) && buf.paths.len() <= 4096
    {
        kurva_fit::refine_paths_against_raster(
            &mut buf.paths,
            &buf.qres.rgba_bytes,
            &buf.qres.raster.palette,
            buf.qres.raster.width,
            buf.qres.raster.height,
            0.30,
        );
        stats.times.fit += watch.lap();
    }
    Ok(())
}

fn write_svg_output(
    output: &Path,
    paths: &[VectorPath],
    qres: &QuantizedResult,
    precision: u32,
) -> Result<()> {
    let file = File::create(output)
        .with_context(|| format!("[ERROR] Failed to create SVG output: {}", output.display()))?;
    let mut writer = BufWriter::new(file);
    let render_opts = RenderOptions {
        scale: precision,
        allow_underlay: !qres.diagnostics.has_transparency,
    };
    kurva_svg::write_svg_with_options(
        &mut writer,
        paths,
        &qres.raster.palette,
        qres.raster.width,
        qres.raster.height,
        render_opts,
    )
    .context("[ERROR] SVG rendering failed")?;
    writer
        .flush()
        .with_context(|| format!("[ERROR] Failed to flush SVG output: {}", output.display()))?;
    Ok(())
}
