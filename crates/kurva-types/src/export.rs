//! Additive production SVG export configuration types.

use serde::{Deserialize, Serialize};

/// Controls how overlapping parent/child regions are stacked in SVG output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum StackingMode {
    #[default]
    Auto,
    Stacked,
    Cutout,
}

/// Controls anti-conflation gap-filler stroke emission along shared borders.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum GapFillerMode {
    #[default]
    Auto,
    Off,
    Custom(f64),
}

/// Controls `<g>` container grouping in SVG output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GroupByMode {
    #[default]
    None,
    Color,
    Parent,
    Layer,
}

/// Controls whether regions are filled or chains are emitted as single-pass strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DrawStyle {
    #[default]
    Fill,
    StrokeEdges,
}

/// Production SVG export configuration preserving `v2.2.0` defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SvgExportOptions {
    pub scale: u32,
    pub allow_underlay: bool,
    pub stacking: StackingMode,
    pub gap_filler: GapFillerMode,
    pub group_by: GroupByMode,
    pub draw_style: DrawStyle,
}

impl Default for SvgExportOptions {
    fn default() -> Self {
        Self {
            scale: 2,
            allow_underlay: true,
            stacking: StackingMode::Auto,
            gap_filler: GapFillerMode::Auto,
            group_by: GroupByMode::None,
            draw_style: DrawStyle::Fill,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_export_options_default_deserializes_from_empty_json() {
        let parsed: SvgExportOptions =
            serde_json::from_str("{}").expect("empty json must deserialize with defaults");
        assert_eq!(parsed, SvgExportOptions::default());
        assert_eq!(parsed.scale, 2);
        assert!(parsed.allow_underlay);
        assert_eq!(parsed.stacking, StackingMode::Auto);
        assert_eq!(parsed.gap_filler, GapFillerMode::Auto);
        assert_eq!(parsed.group_by, GroupByMode::None);
        assert_eq!(parsed.draw_style, DrawStyle::Fill);
    }

    #[test]
    fn svg_export_options_roundtrip() {
        let opts = SvgExportOptions {
            scale: 3,
            allow_underlay: false,
            stacking: StackingMode::Cutout,
            gap_filler: GapFillerMode::Custom(1.25),
            group_by: GroupByMode::Parent,
            draw_style: DrawStyle::StrokeEdges,
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: SvgExportOptions = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, opts);
    }
}
