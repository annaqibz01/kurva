//! Wall-clock measurement and technical run reporting.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::args::Verbosity;

/// Wall-clock durations for each pipeline stage plus the whole run.
#[derive(Debug, Default)]
pub struct StageTimes {
    pub color: Duration,
    pub contour: Duration,
    pub poly: Duration,
    pub fit: Duration,
    pub svg: Duration,
    pub total: Duration,
}

impl StageTimes {
    /// Per-stage milliseconds in execution order.
    pub fn stages(&self) -> [(&'static str, f64); 5] {
        [
            ("color", millis(self.color)),
            ("contour", millis(self.contour)),
            ("poly", millis(self.poly)),
            ("fit", millis(self.fit)),
            ("svg", millis(self.svg)),
        ]
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub fn log_input(verbosity: Verbosity, input: &Path, bytes: usize) {
    if verbosity == Verbosity::Verbose {
        println!("[INFO] input: {} ({bytes} bytes read)", input.display());
    }
}

/// Monotonic stopwatch; every `lap` returns the time since the previous one.
#[derive(Debug)]
pub struct Stopwatch {
    origin: Instant,
    last: Instant,
}

impl Stopwatch {
    pub fn start() -> Self {
        let now = Instant::now();
        Self {
            origin: now,
            last: now,
        }
    }

    pub fn lap(&mut self) -> Duration {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last);
        self.last = now;
        elapsed
    }

    pub fn total(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// Counters describing the artefacts produced by one run.
#[derive(Debug, Default)]
pub struct RunStats {
    pub width: usize,
    pub height: usize,
    pub palette: usize,
    pub contours: usize,
    pub vertices: usize,
    pub spans: usize,
    pub paths: usize,
    pub svg_bytes: usize,
    pub mode: &'static str,
    pub profile: Option<&'static str>,
    pub has_transparency: bool,
    pub resolved_tuning: Option<(f64, f64, f64, u32)>,
    pub times: StageTimes,
}

impl RunStats {
    /// Megapixels processed per second over the whole run.
    pub fn throughput(&self) -> f64 {
        let megapixels = (self.width.saturating_mul(self.height)) as f64 / 1_000_000.0;
        let seconds = self.times.total.as_secs_f64();
        if seconds > 0.0 {
            megapixels / seconds
        } else {
            0.0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn populate(
        &mut self,
        qres: &kurva_color::QuantizedResult,
        contours: usize,
        polylines: &[kurva_types::SimplifiedPolyline],
        paths: &[kurva_types::VectorPath],
        output: &Path,
        mode: &'static str,
        resolved_tuning: (f64, f64, f64, u32),
    ) {
        self.width = qres.raster.width;
        self.height = qres.raster.height;
        self.palette = qres.raster.palette.len();
        self.contours = contours;
        self.vertices = polylines.iter().map(|line| line.points.len()).sum();
        self.spans = paths.iter().map(|path| path.segments.len()).sum();
        self.paths = paths.len();
        self.svg_bytes = std::fs::metadata(output)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        self.profile = Some(qres.diagnostics.profile.name());
        self.has_transparency = qres.diagnostics.has_transparency;
        self.mode = mode;
        self.resolved_tuning = Some(resolved_tuning);
    }

    /// Emit the report for the selected verbosity; quiet prints nothing.
    pub fn report(&self, verbosity: Verbosity, input: &Path, output: &Path) {
        if self.paths == 0 {
            println!("[WARN] no vector paths produced from {}", input.display());
        }
        let summary = format!(
            "[INFO] kurva: {} -> {} ({} paths, {} colors, {:.2} ms)",
            input.display(),
            output.display(),
            self.paths,
            self.palette,
            millis(self.times.total)
        );
        match verbosity {
            Verbosity::Quiet => {}
            Verbosity::Normal => println!("{summary}"),
            Verbosity::Verbose => {
                println!(
                    "[INFO] mode: {}, profile: {}, transparent: {}",
                    self.mode,
                    self.profile.unwrap_or("unknown"),
                    self.has_transparency
                );
                if let Some((eps, corner, err, prec)) = self.resolved_tuning {
                    println!(
                        "[INFO] tuning: epsilon={eps:.2}, corner={corner:.1}, error={err:.2}, precision={prec}"
                    );
                }
                println!(
                    "[INFO] canvas: {}x{} ({} px), palette: {} colors",
                    self.width,
                    self.height,
                    self.width.saturating_mul(self.height),
                    self.palette
                );
                for (stage, elapsed) in self.times.stages() {
                    println!("[INFO] stage {stage}: {elapsed:.2} ms");
                }
                println!(
                    "[INFO] contours: {} ({} simplified vertices)",
                    self.contours, self.vertices
                );
                println!(
                    "[INFO] bezier spans: {}, output: {} bytes",
                    self.spans, self.svg_bytes
                );
                println!(
                    "[INFO] total: {:.2} ms ({:.2} MP/s)",
                    millis(self.times.total),
                    self.throughput()
                );
                println!("{summary}");
            }
        }
    }
}
