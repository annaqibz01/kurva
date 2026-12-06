//! Direct fixed-point SVG serialization from [`VectorGraph`].

use std::io::Write;

use kurva_types::{ColorRgb, GraphChain, VectorGraph};

use crate::lattice::DEFAULT_SCALE;
use crate::{write_svg_with_options, RenderOptions, SvgError};

/// Serialize a [`VectorGraph`] into a standalone SVG document.
pub fn render_svg_graph(graph: &VectorGraph) -> Result<String, SvgError> {
    render_svg_graph_with_precision(graph, DEFAULT_SCALE)
}

/// Serialize a [`VectorGraph`] with an explicit fixed-point decimal scale.
pub fn render_svg_graph_with_precision(
    graph: &VectorGraph,
    scale: u32,
) -> Result<String, SvgError> {
    let mut out = Vec::new();
    write_svg_graph_with_options(
        &mut out,
        graph,
        RenderOptions {
            scale,
            allow_underlay: true,
        },
    )?;
    String::from_utf8(out).map_err(|err| SvgError::Serialization(err.to_string()))
}

/// Stream a [`VectorGraph`] directly as an SVG document into `writer`.
pub fn write_svg_graph_with_options<W: Write>(
    mut writer: W,
    graph: &VectorGraph,
    options: RenderOptions,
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

    if graph.chains.iter().any(|c| c.stroke_width.is_some()) {
        return write_stroke_svg(&mut writer, graph, options.scale.min(6) as usize);
    }
    if graph
        .regions
        .iter()
        .any(|r| !matches!(r.fill, kurva_types::FillStyle::Solid(_)))
    {
        return crate::gradient_emit::write_gradient_svg(
            &mut writer,
            graph,
            options.scale.min(6) as usize,
        );
    }

    let mut palette: Vec<ColorRgb> = graph.palette.clone();
    for region in &graph.regions {
        if !palette.contains(&region.color) {
            palette.push(region.color);
        }
    }

    let mut paths = graph.to_vector_paths();
    let mut path_idx = 0usize;
    let mut order: Vec<usize> = (0..graph.regions.len()).collect();
    order.sort_by(|&a, &b| {
        graph.regions[b]
            .signed_area
            .abs()
            .total_cmp(&graph.regions[a].signed_area.abs())
            .then_with(|| graph.regions[a].id.cmp(&graph.regions[b].id))
    });
    for r_idx in order {
        let region = &graph.regions[r_idx];
        let color_id = palette
            .iter()
            .position(|&c| c == region.color)
            .and_then(|p| u8::try_from(p).ok())
            .ok_or(SvgError::PaletteOutOfRange)?;
        let loop_count = 1 + region.holes.len();
        for _ in 0..loop_count {
            if let Some(vp) = paths.get_mut(path_idx) {
                vp.color_id = color_id;
            }
            path_idx += 1;
        }
    }

    write_svg_with_options(
        &mut writer,
        &paths,
        &palette,
        graph.width,
        graph.height,
        options,
    )
}

fn write_stroke_svg<W: Write>(
    writer: &mut W,
    graph: &VectorGraph,
    prec: usize,
) -> Result<(), SvgError> {
    writeln!(
        writer,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" width=\"{}\" height=\"{}\">",
        graph.width, graph.height, graph.width, graph.height
    )?;
    if let Some(bg) = graph.bg_color {
        writeln!(
            writer,
            "  <rect width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\"/>",
            graph.width, graph.height, bg.r, bg.g, bg.b
        )?;
    }
    let ink = graph
        .palette
        .last()
        .copied()
        .unwrap_or(ColorRgb::new(28, 30, 34));
    for chain in &graph.chains {
        let Some(sw) = chain.stroke_width else {
            continue;
        };
        let d = format_chain_d(chain, prec);
        if d.is_empty() {
            continue;
        }
        writeln!(
            writer,
            "  <path d=\"{d}\" fill=\"none\" stroke=\"#{:02x}{:02x}{:02x}\" stroke-width=\"{sw:.prec$}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
            ink.r, ink.g, ink.b
        )?;
    }
    writeln!(writer, "</svg>")?;
    Ok(())
}

fn format_chain_d(chain: &GraphChain, prec: usize) -> String {
    if !chain.segments.is_empty() {
        let first = chain.segments[0].p0;
        let mut d = format!("M{:.prec$},{:.prec$}", first.x, first.y);
        for seg in &chain.segments {
            d.push_str(&format!(
                " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                seg.p1.x, seg.p1.y, seg.p2.x, seg.p2.y, seg.p3.x, seg.p3.y
            ));
        }
        return d;
    }
    if chain.samples.len() >= 2 {
        let first = chain.samples[0];
        let mut d = format!("M{:.prec$},{:.prec$}", first.x, first.y);
        for pt in &chain.samples[1..] {
            d.push_str(&format!(" L{:.prec$},{:.prec$}", pt.x, pt.y));
        }
        return d;
    }
    String::new()
}

#[cfg(test)]
#[path = "graph_render_tests.rs"]
mod tests;
