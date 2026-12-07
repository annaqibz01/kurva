//! KARST-v2: watertight multi-material contours from indexed rasters.
//!
//! The pipeline turns a raster into a pointer-free cell complex and returns one
//! closed cycle per boundary component:
//!
//! 1. [`scanline`] emits unit boundary edges on the dual pixel-corner lattice.
//! 2. [`topology`] assembles twins, the rotation system and the face cycles.
//! 3. [`subpixel`] relaxes junctions onto their bilinear level-set iso-value.
//! 4. [`geometry`] measures signed area and classifies shells against holes.
//!
//! Every material interface is shared by exactly two half-edges, so the output
//! is watertight by construction: no gap, no overlap, no duplicated border.
#![forbid(unsafe_code)]

mod arena;
mod centerline;
mod centerline_trace;
mod depixelize;
mod depixelize_graph;
mod depixelize_voronoi;
mod error;
mod geometry;
mod graph_export;
mod graph_regions;
mod pixel_art_grid;
mod rgb_smooth;
mod rgb_subpixel;
mod scanline;
mod subpixel;
mod topology;

pub use arena::{Arena, EdgeId, Face, FaceId, HalfEdge, HalfEdgeId, Vertex, VertexId, NULL_INDEX};
pub use centerline::extract_centerline_vector_graph;
pub use depixelize::depixelize_to_vector_graph;
pub use error::ContourError;
pub use graph_export::{extract_vector_graph, extract_vector_graph_with_rgba};
pub use pixel_art_grid::extract_pixel_art_vector_graph;
pub use scanline::EXTERIOR_COLOR;

use kurva_types::{IndexedRaster, Point2D, RawContour};

/// Upper bound on the pre-allocated arena slots, so a huge canvas grows on
/// demand instead of reserving the worst case up front.
const CAPACITY_CEILING: usize = 1 << 18;

/// Validate the raster header and its flat index buffer.
fn validate(raster: &IndexedRaster) -> Result<usize, ContourError> {
    if raster.width == 0 || raster.height == 0 {
        return Err(ContourError::EmptyCanvas);
    }
    let expected = raster.width.saturating_mul(raster.height);
    if raster.indices.len() != expected {
        return Err(ContourError::InconsistentRaster {
            expected,
            actual: raster.indices.len(),
        });
    }
    Ok(expected)
}

fn extract_with(
    raster: &IndexedRaster,
    pixels: Option<rgb_subpixel::PixelBuffer<'_>>,
) -> Result<Vec<RawContour>, ContourError> {
    let expected = validate(raster)?;
    if let Some(buf) = pixels {
        let channels = buf.channels();
        let expected_bytes = expected.saturating_mul(channels);
        if buf.as_bytes().len() != expected_bytes {
            return Err(ContourError::InconsistentRaster {
                expected: expected_bytes,
                actual: buf.as_bytes().len(),
            });
        }
    }

    let estimate = expected.min(CAPACITY_CEILING);
    let mut arena = Arena::with_capacity(estimate, estimate.saturating_mul(4), estimate);

    scanline::emit_boundary(&mut arena, raster)?;
    topology::link_rotation(&mut arena)?;
    topology::extract_faces(&mut arena)?;
    subpixel::adjust_vertices(&mut arena, raster)?;
    if let Some(buf) = pixels {
        rgb_subpixel::adjust_vertices_pixels(&mut arena, raster, buf)?;
    }
    geometry::classify_faces(&mut arena)?;

    let face_count = u32::try_from(arena.faces.len())
        .map_err(|_| ContourError::Topology("face arena exhausted 32-bit handles".to_string()))?;
    let mut contours = Vec::with_capacity(arena.faces.len());
    for face_id in 0..face_count {
        let face = *arena.face(face_id)?;
        if face.is_exterior {
            continue;
        }
        let points = geometry::face_cycle_points(&arena, face_id)?
            .into_iter()
            .map(|(x, y)| Point2D::new(x, y))
            .collect();
        contours.push(RawContour {
            color_id: face.color_id,
            points,
            is_hole: face.is_hole,
        });
    }
    Ok(contours)
}

/// Extract every material contour of `raster` with subpixel coordinates.
///
/// The result holds one entry per boundary component, each flagged by
/// [`RawContour::is_hole`], with the unbounded canvas exterior excluded.
pub fn extract_contours(raster: &IndexedRaster) -> Result<Vec<RawContour>, ContourError> {
    extract_with(raster, None)
}

/// Extract every material contour of `raster` using the original `rgb_bytes`
/// to refine 2-material boundary vertices to subpixel accuracy while locking
/// high-valence topological junctions.
pub fn extract_contours_with_rgb(
    raster: &IndexedRaster,
    rgb_bytes: &[u8],
) -> Result<Vec<RawContour>, ContourError> {
    extract_with(raster, Some(rgb_subpixel::PixelBuffer::Rgb(rgb_bytes)))
}

/// Extract every material contour of `raster` using interleaved `rgba_bytes`
/// to refine both 2-material interior edges and opaque-to-transparent boundaries.
pub fn extract_contours_with_rgba(
    raster: &IndexedRaster,
    rgba_bytes: &[u8],
) -> Result<Vec<RawContour>, ContourError> {
    extract_with(raster, Some(rgb_subpixel::PixelBuffer::Rgba(rgba_bytes)))
}

#[cfg(test)]
mod tests;
