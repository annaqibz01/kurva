//! Validation and default/auto-override resolution for parsed flags.

use std::path::PathBuf;

use anyhow::{bail, Result};

use kurva_export::ExportFormat;
use kurva_types::{DrawStyle, GapFillerMode, GroupByMode, StackingMode};

use super::spec::{Preset, Verbosity, MAX_COLORS, MAX_PRECISION, MIN_PRECISION, USAGE};
use super::CliConfig;

/// Accumulator for one parse pass; unset fields resolve via Auto Mode or static preset.
#[derive(Debug, Default)]
pub(super) struct Raw {
    pub(super) input: Option<PathBuf>,
    pub(super) output: Option<PathBuf>,
    pub(super) colors: Option<usize>,
    pub(super) error_threshold: Option<f64>,
    pub(super) corner_threshold: Option<f64>,
    pub(super) epsilon: Option<f64>,
    pub(super) precision: Option<u32>,
    pub(super) preset: Option<Preset>,
    pub(super) stacking: StackingMode,
    pub(super) gap_filler: GapFillerMode,
    pub(super) group_by: GroupByMode,
    pub(super) draw_style: DrawStyle,
    pub(super) format: Option<ExportFormat>,
    pub(super) verbose: bool,
    pub(super) quiet: bool,
}

impl Raw {
    /// Fold the accumulated flags into a validated configuration.
    pub(super) fn resolve(self) -> Result<CliConfig> {
        if let Some(precision) = self.precision {
            if !(MIN_PRECISION..=MAX_PRECISION).contains(&precision) {
                bail!("[ERROR] --precision must be 2 or 3, got {precision}");
            }
        }
        if self.verbose && self.quiet {
            bail!("[ERROR] --verbose and --quiet are mutually exclusive");
        }
        let verbosity = match (self.quiet, self.verbose) {
            (true, _) => Verbosity::Quiet,
            (false, true) => Verbosity::Verbose,
            (false, false) => Verbosity::Normal,
        };
        let (Some(input), Some(output)) = (self.input, self.output) else {
            bail!("[ERROR] Both --input and --output are required\n\n{USAGE}");
        };

        let static_preset = self.preset.and_then(Preset::tuning);
        let colors = self
            .colors
            .or_else(|| static_preset.map(|p| p.0))
            .map(|c| c.clamp(1, MAX_COLORS));
        let error_threshold = self.error_threshold.or_else(|| static_preset.map(|p| p.1));
        let corner_threshold = self.corner_threshold.or_else(|| static_preset.map(|p| p.2));
        let epsilon = self.epsilon.or_else(|| static_preset.map(|p| p.3));
        let precision = self
            .precision
            .or_else(|| static_preset.map(|_| MIN_PRECISION));
        let format = self.format.unwrap_or_else(|| {
            match output
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                Some("dxf") => ExportFormat::Dxf,
                Some("pdf") => ExportFormat::Pdf,
                Some("eps") => ExportFormat::Eps,
                _ => ExportFormat::Svg,
            }
        });

        Ok(CliConfig {
            input,
            output,
            colors,
            error_threshold,
            corner_threshold,
            epsilon,
            precision,
            preset: self.preset,
            stacking: self.stacking,
            gap_filler: self.gap_filler,
            group_by: self.group_by,
            draw_style: self.draw_style,
            format,
            verbosity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{CliConfig, Command};

    #[test]
    fn parses_production_svg_flags() {
        let cmd = CliConfig::parse([
            "-i".to_string(),
            "in.png".to_string(),
            "-o".to_string(),
            "out.svg".to_string(),
            "--stacking".to_string(),
            "cutout".to_string(),
            "--gap-filler".to_string(),
            "2.5".to_string(),
            "--group-by".to_string(),
            "layer".to_string(),
            "--draw-style".to_string(),
            "stroke-edges".to_string(),
        ])
        .expect("parse");
        let Command::Run(cfg) = cmd else {
            panic!("expected Command::Run");
        };
        assert_eq!(cfg.stacking, StackingMode::Cutout);
        assert_eq!(cfg.gap_filler, GapFillerMode::Custom(2.5));
        assert_eq!(cfg.group_by, GroupByMode::Layer);
        assert_eq!(cfg.draw_style, DrawStyle::StrokeEdges);
    }
}
