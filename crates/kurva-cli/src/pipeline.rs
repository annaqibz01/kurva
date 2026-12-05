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
    let qres = kurva_color::load_and_quantize_rgba(&bytes, quant_opts)
        .context("[ERROR] Color quantization failed")?;
    drop(bytes);
    stats.times.color = watch.lap();

    let epsilon = config.epsilon.unwrap_or(qres.auto_tuning.epsilon);
    let corner = config
        .corner_threshold
        .unwrap_or(qres.auto_tuning.corner_threshold);
    let error = config
        .error_threshold
        .unwrap_or(qres.auto_tuning.error_threshold);
    let precision = config.precision.unwrap_or(qres.auto_tuning.precision);

    let contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
        .context("[ERROR] Contour extraction failed")?;
    stats.times.contour = watch.lap();

    let polylines = kurva_poly::simplify_contours(&contours, epsilon, corner)
        .context("[ERROR] Polygon simplification failed")?;
    stats.times.poly = watch.lap();

    let paths = kurva_fit::fit_polylines(&polylines, error)
        .context("[ERROR] Bezier curve fitting failed")?;
    stats.times.fit = watch.lap();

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
