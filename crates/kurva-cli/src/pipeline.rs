//! End-to-end vectorization: RGBA/auto analysis -> contours -> polylines -> bezier -> SVG.

use std::fs::{self, File};
use std::io::{BufWriter, Write};

use anyhow::{Context, Result};
use kurva_color::{QuantizeOptions, DEFAULT_AUTO_MAX_COLORS};
use kurva_svg::RenderOptions;

use crate::args::CliConfig;
use crate::stats::{self, RunStats, Stopwatch};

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

    let mut epsilon = config.epsilon.unwrap_or(qres.auto_tuning.epsilon);
    let corner = config
        .corner_threshold
        .unwrap_or(qres.auto_tuning.corner_threshold);
    let error = config
        .error_threshold
        .unwrap_or(qres.auto_tuning.error_threshold);
    let precision = config.precision.unwrap_or(qres.auto_tuning.precision);

    let mut contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
        .context("[ERROR] Contour extraction failed")?;
    stats.times.contour = watch.lap();

    let mut polylines = kurva_poly::simplify_contours(&contours, epsilon, corner)
        .context("[ERROR] Polygon simplification failed")?;
    stats.times.poly = watch.lap();

    let (mut paths, report) = kurva_fit::fit_polylines_with_report(&polylines, error)
        .context("[ERROR] Bezier curve fitting failed")?;
    stats.times.fit = watch.lap();

    if config.is_auto() {
        let mut retried = false;
        if !report.flagged_sliver_colors.is_empty() && config.colors.is_none() {
            let dropped = kurva_color::reassign_halo_slivers(
                &mut qres.raster,
                &qres.rgba_bytes,
                &report.flagged_sliver_colors,
            );
            if !dropped.is_empty() {
                contours =
                    kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
                        .context("[ERROR] Contour extraction failed on critic retry")?;
                stats.times.contour += watch.lap();
                polylines = kurva_poly::simplify_contours(&contours, epsilon, corner)
                    .context("[ERROR] Polygon simplification failed on critic retry")?;
                stats.times.poly += watch.lap();
                let (new_paths, _) = kurva_fit::fit_polylines_with_report(&polylines, error)
                    .context("[ERROR] Bezier curve fitting failed on critic retry")?;
                paths = new_paths;
                stats.times.fit += watch.lap();
                retried = true;
            }
        }
        if !retried
            && config.epsilon.is_none()
            && qres.diagnostics.jpeg_noise_score > 0.0
            && report.excessive_span_ratio > 0.35
        {
            epsilon = (epsilon + 0.15).min(1.5);
            polylines = kurva_poly::simplify_contours(&contours, epsilon, corner)
                .context("[ERROR] Polygon simplification failed on noise retry")?;
            stats.times.poly += watch.lap();
            let (new_paths, _) = kurva_fit::fit_polylines_with_report(&polylines, error)
                .context("[ERROR] Bezier curve fitting failed on noise retry")?;
            paths = new_paths;
            stats.times.fit += watch.lap();
        }
    }

    if matches!(
        qres.diagnostics.profile,
        kurva_color::ArtworkProfile::CrispLogoText | kurva_color::ArtworkProfile::NoisyJpegLogo
    ) && paths.len() <= 256
    {
        kurva_fit::refine_paths_against_raster(
            &mut paths,
            &qres.rgba_bytes,
            &qres.raster.palette,
            qres.raster.width,
            qres.raster.height,
            0.30,
        );
        stats.times.fit += watch.lap();
    }

    let file = File::create(&config.output).with_context(|| {
        format!(
            "[ERROR] Failed to create SVG output: {}",
            config.output.display()
        )
    })?;
    let mut writer = BufWriter::new(file);
    let render_opts = RenderOptions {
        scale: precision,
        allow_underlay: !qres.diagnostics.has_transparency,
    };
    kurva_svg::write_svg_with_options(
        &mut writer,
        &paths,
        &qres.raster.palette,
        qres.raster.width,
        qres.raster.height,
        render_opts,
    )
    .context("[ERROR] SVG rendering failed")?;
    writer.flush().with_context(|| {
        format!(
            "[ERROR] Failed to flush SVG output: {}",
            config.output.display()
        )
    })?;
    stats.times.svg = watch.lap();
    stats.times.total = watch.total();

    let mode = config.preset.map_or("auto", |p| p.name());
    stats.populate(
        &qres,
        contours.len(),
        &polylines,
        &paths,
        &config.output,
        mode,
        (epsilon, corner, error, precision),
    );
    stats.report(config.verbosity, &config.input, &config.output);
    Ok(())
}
