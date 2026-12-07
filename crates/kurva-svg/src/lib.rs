//! `kurva-svg`: ALTO-v3 zero-allocation, watertight SVG serialization.
//!
//! Coordinates are quantized once onto an integer lattice, formatted straight
//! from their fixed-point form, and emitted through a context-safe command
//! grammar that picks the cheapest legal encoding of every segment. Paths that
//! share a palette slot become one compound path, and a base rectangle is laid
//! underneath whenever a dominant background color covers the canvas.
#![forbid(unsafe_code)]

mod arc_emit;
mod arc_primitives;
mod ascii;
mod containment;
mod containment_geom;
mod containment_probe;
mod digits;
mod error;
mod gap_filler;
mod gradient_emit;
mod gradient_oklab;
mod grammar;
mod graph_render;
mod lattice;
pub mod primitive_emit;
mod production_render;
mod segment;
mod stacking;
pub mod supporting_tree;
#[cfg(test)]
mod supporting_tree_tests;
mod underlay;
mod writer;

use kurva_types::{ColorRgb, VectorPath};

pub use error::SvgError;
pub use graph_render::{
    render_svg_graph, render_svg_graph_with_precision, write_svg_graph_with_options,
};
pub use production_render::{render_svg_graph_with_options, write_svg_graph_with_export_options};

use ascii::IntToFixedASCII;
use lattice::{Lattice, DEFAULT_SCALE};

/// Controls fixed-point lattice scale and background underlay emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    pub scale: u32,
    pub allow_underlay: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            scale: DEFAULT_SCALE,
            allow_underlay: true,
        }
    }
}

/// Serializes `paths` into a standalone SVG document.
///
/// # Errors
///
/// Returns [`SvgError::EmptyCanvas`] when either canvas dimension is zero and
/// [`SvgError::PaletteOutOfRange`] when a path references a missing color.
pub fn render_svg(
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
) -> Result<String, SvgError> {
    render_svg_with_precision(paths, palette, width, height, DEFAULT_SCALE)
}

/// Serializes `paths` with an explicit fixed-point decimal scale.
pub fn render_svg_with_precision(
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    scale: u32,
) -> Result<String, SvgError> {
    render_svg_with_options(
        paths,
        palette,
        width,
        height,
        RenderOptions {
            scale,
            allow_underlay: true,
        },
    )
}

/// Serializes `paths` with explicit [`RenderOptions`].
pub fn render_svg_with_options(
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    options: RenderOptions,
) -> Result<String, SvgError> {
    let bytes = serialize_svg_bytes(paths, palette, width, height, options)?;
    String::from_utf8(bytes).map_err(|error| SvgError::Serialization(error.to_string()))
}

/// Streams a standalone SVG document into `writer` using the default precision.
pub fn write_svg<W: std::io::Write>(
    writer: &mut W,
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
) -> Result<(), SvgError> {
    write_svg_with_precision(writer, paths, palette, width, height, DEFAULT_SCALE)
}

/// Streams a standalone SVG document into `writer` with an explicit fixed-point
/// decimal scale.
pub fn write_svg_with_precision<W: std::io::Write>(
    writer: &mut W,
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    scale: u32,
) -> Result<(), SvgError> {
    write_svg_with_options(
        writer,
        paths,
        palette,
        width,
        height,
        RenderOptions {
            scale,
            allow_underlay: true,
        },
    )
}

/// Streams a standalone SVG document into `writer` with explicit [`RenderOptions`].
pub fn write_svg_with_options<W: std::io::Write>(
    writer: &mut W,
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    options: RenderOptions,
) -> Result<(), SvgError> {
    let bytes = serialize_svg_bytes(paths, palette, width, height, options)?;
    writer.write_all(&bytes)?;
    Ok(())
}

fn serialize_svg_bytes(
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    options: RenderOptions,
) -> Result<Vec<u8>, SvgError> {
    if width == 0 || height == 0 {
        return Err(SvgError::EmptyCanvas { width, height });
    }
    if paths
        .iter()
        .any(|path| usize::from(path.color_id) >= palette.len())
    {
        return Err(SvgError::PaletteOutOfRange);
    }

    let lattice = Lattice::new(options.scale);
    let segments: usize = paths.iter().map(|path| path.segments.len()).sum();
    let capacity = 256 + segments.saturating_mul(80) + palette.len().saturating_mul(64);

    let mut out = IntToFixedASCII::with_capacity(capacity, lattice);
    emit_header(&mut out, width, height);

    let layers = underlay::group(paths, lattice);
    let mut emitted_underlay = false;
    if options.allow_underlay {
        if let Some(color) = underlay::background(&layers, palette, width, height, lattice) {
            underlay::emit_rect(&mut out, width, height, color);
            emitted_underlay = true;
        }
    }
    let skip_dominant = emitted_underlay && layers.len() > 1;
    for (idx, layer) in layers.iter().enumerate() {
        if skip_dominant && idx == 0 {
            continue;
        }
        let Some(fill) = palette.get(usize::from(layer.color_id)).copied() else {
            continue;
        };
        writer::emit_compound(&mut out, &layer.paths, fill, lattice);
    }
    out.push_bytes(b"</svg>");
    Ok(out.into_bytes())
}

fn emit_header(out: &mut IntToFixedASCII, width: usize, height: usize) {
    out.push_bytes(b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"");
    out.push_unsigned(width as u64);
    out.push_bytes(b"\" height=\"");
    out.push_unsigned(height as u64);
    out.push_bytes(b"\" viewBox=\"0 0 ");
    out.push_unsigned(width as u64);
    out.push_bytes(b" ");
    out.push_unsigned(height as u64);
    out.push_bytes(b"\">");
}

#[cfg(test)]
mod tests;
