//! Crisp integer-grid VectorGraph extraction for pixel-art rasters.

use crate::arena::Arena;
use crate::depixelize::downsample_raster;
use crate::error::ContourError;
use crate::graph_export::arena_to_vector_graph;
use crate::{geometry, scanline, topology, validate, CAPACITY_CEILING};
use kurva_types::{IndexedRaster, Point2D, VectorGraph};

/// Extracts a watertight, exact pixel-grid [`VectorGraph`] for `PixelArt` rasters
/// without subpixel corner rounding, downsampling integer-upscaled blocks by mode.
pub fn extract_pixel_art_vector_graph(
    raster: &IndexedRaster,
    upscale_factor: usize,
) -> Result<VectorGraph, ContourError> {
    let orig_expected = validate(raster)?;
    let (orig_w, orig_h) = (raster.width, raster.height);
    let factor = upscale_factor.max(1);
    let native = if factor > 1 && orig_w.is_multiple_of(factor) && orig_h.is_multiple_of(factor) {
        downsample_raster(raster, factor)
    } else {
        raster.clone()
    };

    let expected = validate(&native)?;
    let estimate = expected.min(CAPACITY_CEILING);
    let mut arena = Arena::with_capacity(estimate, estimate.saturating_mul(4), estimate);

    scanline::emit_boundary(&mut arena, &native)?;
    topology::link_rotation(&mut arena)?;
    topology::extract_faces(&mut arena)?;
    geometry::classify_faces(&mut arena)?;

    let mut graph = arena_to_vector_graph(&arena, &native)?;
    let eff_scale = if native.width < orig_w && factor > 1 {
        factor
    } else {
        1
    };

    if eff_scale > 1 && orig_expected > 0 {
        let s = eff_scale as f64;
        for node in &mut graph.nodes {
            node.pos = Point2D::new(node.pos.x * s, node.pos.y * s);
        }
        for chain in &mut graph.chains {
            for pt in &mut chain.samples {
                *pt = Point2D::new(pt.x * s, pt.y * s);
            }
        }
        for region in &mut graph.regions {
            region.signed_area *= s * s;
        }
    }

    graph.width = orig_w;
    graph.height = orig_h;
    graph.upscale_factor = eff_scale;
    graph.is_pixel_art = true;
    Ok(graph)
}
