//! Direct fixed-point SVG serialization from [`VectorGraph`].

use std::io::Write;

use kurva_types::{ColorRgb, VectorGraph};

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

#[cfg(test)]
#[path = "graph_render_tests.rs"]
mod tests;
