//! Production SVG rendering with stacking, gap-filler, native arcs, grouping, and stroke-edges.

use std::collections::BTreeMap;
use std::io::Write;

use kurva_types::{
    ColorRgb, DrawStyle, GraphChain, GroupByMode, StackingMode, SvgExportOptions, VectorGraph,
};

use crate::arc_emit::{
    format_chain_d, format_directed_loop, format_segments_loop, graph_has_arc_primitives,
};
use crate::gap_filler::{
    resolve_gap_filler_width, write_gap_filler_clip_defs, write_gap_filler_group,
};
use crate::stacking::{ordered_regions, region_loops, resolve_stacking_mode};
use crate::{write_svg_graph_with_options, RenderOptions, SvgError};

/// Serialize a [`VectorGraph`] using production [`SvgExportOptions`].
pub fn render_svg_graph_with_options(
    graph: &VectorGraph,
    options: &SvgExportOptions,
) -> Result<String, SvgError> {
    let mut out = Vec::new();
    write_svg_graph_with_export_options(&mut out, graph, options)?;
    String::from_utf8(out).map_err(|err| SvgError::Serialization(err.to_string()))
}

/// Stream a [`VectorGraph`] into `writer` using production [`SvgExportOptions`].
pub fn write_svg_graph_with_export_options<W: Write>(
    mut writer: W,
    graph: &VectorGraph,
    options: &SvgExportOptions,
) -> Result<(), SvgError> {
    if graph.width == 0 || graph.height == 0 {
        return Err(SvgError::EmptyCanvas {
            width: graph.width,
            height: graph.height,
        });
    }
    graph
        .validate_watertightness()
        .map_err(SvgError::Serialization)?;

    let prec = options.scale.clamp(2, 6) as usize;
    if options.draw_style == DrawStyle::StrokeEdges {
        return write_stroke_edges_svg(&mut writer, graph, options, prec);
    }

    let stacking = resolve_stacking_mode(graph, options.stacking);
    let gap_px = resolve_gap_filler_width(graph, options);
    let has_arcs = graph_has_arc_primitives(graph);

    if stacking == StackingMode::Stacked
        && gap_px.is_none()
        && options.group_by == GroupByMode::None
        && !has_arcs
    {
        return write_svg_graph_with_options(
            writer,
            graph,
            RenderOptions {
                scale: options.scale,
                allow_underlay: options.allow_underlay,
            },
        );
    }

    write_svg_header(&mut writer, graph.width, graph.height)?;
    let has_clip = if gap_px.is_some() {
        write_gap_filler_clip_defs(&mut writer, graph, prec)?
    } else {
        false
    };
    if options.allow_underlay {
        if let Some(bg) = graph.bg_color {
            writeln!(
                writer,
                "  <rect width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\"/>",
                graph.width, graph.height, bg.r, bg.g, bg.b
            )?;
        }
    }
    if let Some(px) = gap_px {
        write_gap_filler_group(&mut writer, graph, px, prec, has_clip)?;
    }

    let ordered = ordered_regions(graph);
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (r_idx, depth) in ordered {
        let region = &graph.regions[r_idx];
        let d = build_region_path_d(graph, r_idx, stacking, has_arcs, prec);
        if d.is_empty() {
            continue;
        }
        let elem = format!(
            "<path d=\"{d}\" fill=\"#{:02x}{:02x}{:02x}\" fill-rule=\"nonzero\"/>",
            region.color.r, region.color.g, region.color.b
        );
        if options.group_by == GroupByMode::None {
            writeln!(writer, "  {elem}")?;
        } else {
            let key = group_key(
                options.group_by,
                region.color,
                region.parent_region,
                region.id,
                depth,
            );
            groups.entry(key).or_default().push(elem);
        }
    }
    write_grouped_elements(&mut writer, &groups)?;
    writeln!(writer, "</svg>")?;
    Ok(())
}

fn build_region_path_d(
    graph: &VectorGraph,
    r_idx: usize,
    stacking: StackingMode,
    has_arcs: bool,
    prec: usize,
) -> String {
    if stacking == StackingMode::Cutout {
        let loops = region_loops(graph, r_idx, StackingMode::Cutout);
        let mut d = String::new();
        for lp in loops {
            let part = format_segments_loop(&lp, prec);
            if !part.is_empty() {
                d.push_str(&part);
            }
        }
        return d;
    }
    let region = &graph.regions[r_idx];
    if has_arcs {
        let mut d = format_directed_loop(graph, &region.outer, prec);
        for hole in &region.holes {
            d.push_str(&format_directed_loop(graph, hole, prec));
        }
        return d;
    }
    let loops = region_loops(graph, r_idx, StackingMode::Stacked);
    let mut d = String::new();
    for lp in loops {
        let part = format_segments_loop(&lp, prec);
        if !part.is_empty() {
            d.push_str(&part);
        }
    }
    d
}

fn write_stroke_edges_svg<W: Write>(
    writer: &mut W,
    graph: &VectorGraph,
    options: &SvgExportOptions,
    prec: usize,
) -> Result<(), SvgError> {
    write_svg_header(writer, graph.width, graph.height)?;
    if options.allow_underlay {
        if let Some(bg) = graph.bg_color {
            writeln!(
                writer,
                "  <rect width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\"/>",
                graph.width, graph.height, bg.r, bg.g, bg.b
            )?;
        }
    }
    let mut chains: Vec<&GraphChain> = graph.chains.iter().collect();
    chains.sort_by_key(|c| c.id);
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for chain in chains {
        let d = format_chain_d(chain, prec);
        if d.is_empty() {
            continue;
        }
        let color = chain_stroke_color(graph, chain);
        let sw = chain.stroke_width.unwrap_or(1.0);
        let elem = format!(
            "<path d=\"{d}\" fill=\"none\" stroke=\"#{:02x}{:02x}{:02x}\" stroke-width=\"{sw:.prec$}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
            color.r, color.g, color.b
        );
        if options.group_by == GroupByMode::None {
            writeln!(writer, "  {elem}")?;
        } else {
            let key = match options.group_by {
                GroupByMode::Color => {
                    format!("color-{:02x}{:02x}{:02x}", color.r, color.g, color.b)
                }
                GroupByMode::Parent => format!(
                    "region-{}",
                    chain.left_region.or(chain.right_region).unwrap_or(0)
                ),
                GroupByMode::Layer => "layer-0".to_string(),
                GroupByMode::None => String::new(),
            };
            groups.entry(key).or_default().push(elem);
        }
    }
    write_grouped_elements(writer, &groups)?;
    writeln!(writer, "</svg>")?;
    Ok(())
}

fn chain_stroke_color(graph: &VectorGraph, chain: &GraphChain) -> ColorRgb {
    chain
        .left_region
        .or(chain.right_region)
        .and_then(|id| graph.regions.iter().find(|r| r.id == id))
        .map(|r| r.color)
        .unwrap_or_else(|| {
            graph
                .palette
                .last()
                .copied()
                .unwrap_or(ColorRgb::new(28, 30, 34))
        })
}

fn group_key(
    mode: GroupByMode,
    color: ColorRgb,
    parent: Option<usize>,
    id: usize,
    depth: usize,
) -> String {
    match mode {
        GroupByMode::None => String::new(),
        GroupByMode::Color => format!("color-{:02x}{:02x}{:02x}", color.r, color.g, color.b),
        GroupByMode::Parent => format!("region-{}", parent.unwrap_or(id)),
        GroupByMode::Layer => format!("layer-{depth}"),
    }
}

fn write_grouped_elements<W: Write>(
    writer: &mut W,
    groups: &BTreeMap<String, Vec<String>>,
) -> Result<(), SvgError> {
    for (id, elems) in groups {
        writeln!(writer, "  <g id=\"{id}\">")?;
        for elem in elems {
            writeln!(writer, "    {elem}")?;
        }
        writeln!(writer, "  </g>")?;
    }
    Ok(())
}

fn write_svg_header<W: Write>(writer: &mut W, width: usize, height: usize) -> Result<(), SvgError> {
    writeln!(
        writer,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">"
    )?;
    Ok(())
}

#[cfg(test)]
#[path = "production_render_tests.rs"]
mod tests;
