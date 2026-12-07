//! Anti-conflation gap-filler underlay strokes for transparent or cutout SVGs.

use std::io::Write;

use kurva_types::{ColorRgb, GapFillerMode, StackingMode, SvgExportOptions, VectorGraph};

use crate::arc_emit::format_chain_d;
use crate::stacking::{chain_refs_to_segments, resolve_stacking_mode};
use crate::SvgError;

const AUTO_GAP_FILLER_PX: f64 = 1.75;
const MIN_GAP_FILLER_PX: f64 = 0.1;
const MAX_GAP_FILLER_PX: f64 = 20.0;

/// Determine the gap-filler stroke width in pixels, or `None` when disabled.
pub fn resolve_gap_filler_width(graph: &VectorGraph, options: &SvgExportOptions) -> Option<f64> {
    match options.gap_filler {
        GapFillerMode::Off => None,
        GapFillerMode::Custom(px) => {
            if px.is_finite() && px > 0.0 {
                Some(px.clamp(MIN_GAP_FILLER_PX, MAX_GAP_FILLER_PX))
            } else {
                None
            }
        }
        GapFillerMode::Auto => {
            let stacking = resolve_stacking_mode(graph, options.stacking);
            let transparent = graph.bg_color.is_none() || !options.allow_underlay;
            if transparent || stacking == StackingMode::Cutout {
                Some(AUTO_GAP_FILLER_PX)
            } else {
                None
            }
        }
    }
}

/// Emit `<defs><clipPath id="gap-filler-clip">...</clipPath></defs>` if needed.
pub fn write_gap_filler_clip_defs<W: Write>(
    writer: &mut W,
    graph: &VectorGraph,
    prec: usize,
) -> Result<bool, SvgError> {
    let shared_count = shared_interior_chains(graph).count();
    if shared_count == 0 || graph.regions.is_empty() {
        return Ok(false);
    }
    writeln!(writer, "  <defs>")?;
    writeln!(writer, "    <clipPath id=\"gap-filler-clip\">")?;
    let mut regions: Vec<usize> = (0..graph.regions.len()).collect();
    regions.sort_by_key(|&idx| graph.regions[idx].id);
    for idx in regions {
        let segs = chain_refs_to_segments(graph, &graph.regions[idx].outer);
        if segs.is_empty() {
            continue;
        }
        let d = crate::arc_emit::format_segments_loop(&segs, prec);
        if !d.is_empty() {
            writeln!(writer, "      <path d=\"{d}\"/>")?;
        }
    }
    writeln!(writer, "    </clipPath>")?;
    writeln!(writer, "  </defs>")?;
    Ok(true)
}

/// Emit the `<g id="gap-filler" clip-path="url(#gap-filler-clip)">` underlay group.
pub fn write_gap_filler_group<W: Write>(
    writer: &mut W,
    graph: &VectorGraph,
    stroke_px: f64,
    prec: usize,
    has_clip: bool,
) -> Result<(), SvgError> {
    let mut chains: Vec<_> = shared_interior_chains(graph).collect();
    if chains.is_empty() {
        return Ok(());
    }
    chains.sort_by_key(|c| c.id);
    if has_clip {
        writeln!(
            writer,
            "  <g id=\"gap-filler\" clip-path=\"url(#gap-filler-clip)\">"
        )?;
    } else {
        writeln!(writer, "  <g id=\"gap-filler\">")?;
    }
    for chain in chains {
        let (Some(lid), Some(rid)) = (chain.left_region, chain.right_region) else {
            continue;
        };
        let Some(c1) = graph.regions.iter().find(|r| r.id == lid).map(|r| r.color) else {
            continue;
        };
        let Some(c2) = graph.regions.iter().find(|r| r.id == rid).map(|r| r.color) else {
            continue;
        };
        let mid = oklab_midpoint(c1, c2);
        let d = format_chain_d(chain, prec);
        if d.is_empty() {
            continue;
        }
        writeln!(
            writer,
            "    <path d=\"{d}\" fill=\"none\" stroke=\"#{:02x}{:02x}{:02x}\" stroke-width=\"{stroke_px:.prec$}\" stroke-linecap=\"round\" stroke-linejoin=\"round\" vector-effect=\"non-scaling-stroke\"/>",
            mid.r, mid.g, mid.b
        )?;
    }
    writeln!(writer, "  </g>")?;
    Ok(())
}

fn shared_interior_chains(graph: &VectorGraph) -> impl Iterator<Item = &kurva_types::GraphChain> {
    graph
        .chains
        .iter()
        .filter(|c| matches!((c.left_region, c.right_region), (Some(l), Some(r)) if l != r))
}

/// Perceptual Oklab midpoint between two sRGB colors.
pub fn oklab_midpoint(c1: ColorRgb, c2: ColorRgb) -> ColorRgb {
    let (l1, a1, b1) = srgb_to_oklab(c1);
    let (l2, a2, b2) = srgb_to_oklab(c2);
    oklab_to_srgb(0.5 * (l1 + l2), 0.5 * (a1 + a2), 0.5 * (b1 + b2))
}

fn srgb_to_linear(c: u8) -> f64 {
    let v = f64::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn srgb_to_oklab(c: ColorRgb) -> (f64, f64, f64) {
    let r = srgb_to_linear(c.r);
    let g = srgb_to_linear(c.g);
    let b = srgb_to_linear(c.b);
    let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
    let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
    let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
    (
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s,
    )
}

fn oklab_to_srgb(l_in: f64, a_in: f64, b_in: f64) -> ColorRgb {
    let l_ = l_in + 0.396_337_777_4 * a_in + 0.215_803_757_3 * b_in;
    let m_ = l_in - 0.105_561_345_8 * a_in - 0.063_854_172_8 * b_in;
    let s_ = l_in - 0.089_484_177_5 * a_in - 1.291_485_548_0 * b_in;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    ColorRgb::new(
        linear_to_srgb(4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s),
        linear_to_srgb(-1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s),
        linear_to_srgb(-0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s),
    )
}
