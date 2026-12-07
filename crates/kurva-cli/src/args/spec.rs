//! Command-line specification: usage text, defaults, presets and verbosity.

use anyhow::{bail, Result};

/// Palette ceiling enforced by the quantizer.
pub(super) const MAX_COLORS: usize = 256;
/// Lowest ALTO-v3 decimal lattice scale.
pub(super) const MIN_PRECISION: u32 = 2;
/// Highest ALTO-v3 decimal lattice scale.
pub(super) const MAX_PRECISION: u32 = 3;

pub const USAGE: &str = "\
kurva - raster image to SVG vectorizer

USAGE:
    kurva -i <INPUT> -o <OUTPUT> [OPTIONS]

OPTIONS:
    -i, --input <PATH>             Input raster image (PNG or JPEG)
    -o, --output <PATH>            Output SVG file path
    -c, --colors <INT>             Maximum palette colors [default: auto, range: 1..=256]
        --error-threshold <FLOAT>  Bezier fitting tolerance [default: auto]
        --corner-threshold <FLOAT> Cusp angle in degrees [default: auto]
        --epsilon <FLOAT>          RDP polyline tolerance in pixels [default: auto]
        --precision <2|3>          Coordinate decimal scale [default: auto]
        --preset <NAME>            auto | logo | illustration | fast [default: auto]
        --stacking <MODE>          auto | stacked | cutout [default: auto]
        --gap-filler <MODE>        auto | off | <px> [default: auto]
        --group-by <MODE>          none | color | parent | layer [default: none]
        --draw-style <STYLE>       fill | stroke-edges [default: fill]
        --format <FMT>             svg | dxf | pdf | eps [default: auto from -o]
    -v, --verbose                  Log per-stage timings and metrics
    -q, --quiet                    Suppress informational output
    -h, --help                     Print this message
    -V, --version                  Print version";

/// Log verbosity selected on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verbosity {
    Quiet,
    Normal,
    Verbose,
}

/// Turnkey parameter bundles for common artwork classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Auto,
    Logo,
    Illustration,
    Fast,
}

impl Preset {
    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "logo" => Ok(Self::Logo),
            "illustration" => Ok(Self::Illustration),
            "fast" => Ok(Self::Fast),
            other => {
                bail!("[ERROR] Unknown preset: {other} (expected auto, logo, illustration or fast)")
            }
        }
    }

    /// Static `(colors, error_threshold, corner_threshold, epsilon)` for manual presets.
    pub fn tuning(self) -> Option<(usize, f64, f64, f64)> {
        match self {
            Self::Auto => None,
            Self::Logo => Some((8, 1.5, 110.0, 0.8)),
            Self::Illustration => Some((16, 2.5, 130.0, 1.2)),
            Self::Fast => Some((4, 3.0, 120.0, 1.5)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Logo => "logo",
            Self::Illustration => "illustration",
            Self::Fast => "fast",
        }
    }
}

pub(super) fn parse_stacking(value: &str) -> Result<kurva_types::StackingMode> {
    match value {
        "auto" => Ok(kurva_types::StackingMode::Auto),
        "stacked" => Ok(kurva_types::StackingMode::Stacked),
        "cutout" => Ok(kurva_types::StackingMode::Cutout),
        other => {
            bail!("[ERROR] Unknown --stacking mode: {other} (expected auto, stacked, or cutout)")
        }
    }
}

pub(super) fn parse_gap_filler(value: &str) -> Result<kurva_types::GapFillerMode> {
    match value {
        "auto" => Ok(kurva_types::GapFillerMode::Auto),
        "off" => Ok(kurva_types::GapFillerMode::Off),
        other => {
            let px: f64 = other.parse().map_err(|_| {
                anyhow::anyhow!(
                    "[ERROR] Invalid --gap-filler value: {other} (expected auto, off, or positive px)"
                )
            })?;
            if !px.is_finite() || px <= 0.0 {
                bail!("[ERROR] --gap-filler px must be finite and > 0, got {other}");
            }
            Ok(kurva_types::GapFillerMode::Custom(px))
        }
    }
}

pub(super) fn parse_group_by(value: &str) -> Result<kurva_types::GroupByMode> {
    match value {
        "none" => Ok(kurva_types::GroupByMode::None),
        "color" => Ok(kurva_types::GroupByMode::Color),
        "parent" => Ok(kurva_types::GroupByMode::Parent),
        "layer" => Ok(kurva_types::GroupByMode::Layer),
        other => {
            bail!(
                "[ERROR] Unknown --group-by mode: {other} (expected none, color, parent, or layer)"
            )
        }
    }
}

pub(super) fn parse_draw_style(value: &str) -> Result<kurva_types::DrawStyle> {
    match value {
        "fill" => Ok(kurva_types::DrawStyle::Fill),
        "stroke-edges" => Ok(kurva_types::DrawStyle::StrokeEdges),
        other => {
            bail!("[ERROR] Unknown --draw-style: {other} (expected fill or stroke-edges)")
        }
    }
}

pub(super) fn parse_format(value: &str) -> Result<kurva_export::ExportFormat> {
    match value {
        "svg" => Ok(kurva_export::ExportFormat::Svg),
        "dxf" => Ok(kurva_export::ExportFormat::Dxf),
        "pdf" => Ok(kurva_export::ExportFormat::Pdf),
        "eps" => Ok(kurva_export::ExportFormat::Eps),
        other => {
            bail!("[ERROR] Unknown --format: {other} (expected svg, dxf, pdf, or eps)")
        }
    }
}
