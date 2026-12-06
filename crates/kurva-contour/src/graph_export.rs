//! Direct watertight VectorGraph export from the KARST-v2 cell complex.

use crate::arena::{is_null, Arena};
use crate::error::ContourError;
use crate::graph_regions::{assign_parent_regions, build_regions};
use crate::{geometry, rgb_subpixel, scanline, subpixel, topology, validate, CAPACITY_CEILING};
use kurva_types::{DirectedChainRef, GraphChain, GraphNode, IndexedRaster, Point2D, VectorGraph};
use std::collections::BTreeMap;

/// Extract a watertight planar [`VectorGraph`] directly from an [`IndexedRaster`].
pub fn extract_vector_graph(raster: &IndexedRaster) -> Result<VectorGraph, ContourError> {
    extract_vector_graph_impl(raster, None)
}

/// Extract a watertight planar [`VectorGraph`] with RGB subpixel edge localization
/// and corner-preserving Laplacian smoothing (`rgb_smooth`).
pub fn extract_vector_graph_with_rgba(
    raster: &IndexedRaster,
    rgba_bytes: &[u8],
) -> Result<VectorGraph, ContourError> {
    extract_vector_graph_impl(raster, Some(rgba_bytes))
}

fn extract_vector_graph_impl(
    raster: &IndexedRaster,
    rgba_bytes: Option<&[u8]>,
) -> Result<VectorGraph, ContourError> {
    let expected = validate(raster)?;
    if let Some(bytes) = rgba_bytes {
        let expected_bytes = expected.saturating_mul(4);
        if bytes.len() != expected_bytes {
            return Err(ContourError::InconsistentRaster {
                expected: expected_bytes,
                actual: bytes.len(),
            });
        }
    }
    let estimate = expected.min(CAPACITY_CEILING);
    let mut arena = Arena::with_capacity(estimate, estimate.saturating_mul(4), estimate);

    scanline::emit_boundary(&mut arena, raster)?;
    topology::link_rotation(&mut arena)?;
    topology::extract_faces(&mut arena)?;
    subpixel::adjust_vertices(&mut arena, raster)?;
    if let Some(bytes) = rgba_bytes {
        rgb_subpixel::adjust_vertices_pixels(
            &mut arena,
            raster,
            rgb_subpixel::PixelBuffer::Rgba(bytes),
        )?;
    }
    geometry::classify_faces(&mut arena)?;

    arena_to_vector_graph(&arena, raster)
}

pub(crate) fn arena_to_vector_graph(
    arena: &Arena,
    raster: &IndexedRaster,
) -> Result<VectorGraph, ContourError> {
    let v_count = arena.vertices.len();
    let mut outgoing = vec![0usize; v_count];
    for he in &arena.halfedges {
        if (he.origin as usize) < v_count {
            outgoing[he.origin as usize] += 1;
        }
    }
    let mut is_node: Vec<bool> = outgoing.iter().map(|&deg| deg != 2).collect();

    for face_id in 0..arena.faces.len() as u32 {
        let face = *arena.face(face_id)?;
        if face.is_exterior {
            continue;
        }
        let cycle_hes = collect_face_halfedges(arena, face_id)?;
        if !cycle_hes
            .iter()
            .any(|&h| is_node[arena.halfedges[h as usize].origin as usize])
        {
            if let Some(min_v) = cycle_hes
                .iter()
                .map(|&h| arena.halfedges[h as usize].origin as usize)
                .min()
            {
                is_node[min_v] = true;
            }
        }
    }

    let mut vertex_to_node = vec![usize::MAX; v_count];
    let mut nodes = Vec::new();
    let (w_f, h_f) = (raster.width as f64, raster.height as f64);
    for (v_idx, &flag) in is_node.iter().enumerate() {
        if !flag {
            continue;
        }
        let v = arena.vertices[v_idx];
        let on_x = v.x <= 1e-9 || (v.x - w_f).abs() <= 1e-9;
        let on_y = v.y <= 1e-9 || (v.y - h_f).abs() <= 1e-9;
        vertex_to_node[v_idx] = nodes.len();
        nodes.push(GraphNode {
            id: nodes.len(),
            pos: Point2D::new(v.x, v.y),
            valence: outgoing[v_idx],
            is_canvas_edge: on_x || on_y,
            pinned: on_x && on_y,
        });
    }

    let (mut regions, face_to_region) = build_regions(arena, raster)?;
    let mut chains: Vec<GraphChain> = Vec::new();
    let mut canon_map: BTreeMap<u32, usize> = BTreeMap::new();

    for face_id in 0..arena.faces.len() as u32 {
        let face = *arena.face(face_id)?;
        if face.is_exterior {
            continue;
        }
        let Some(region_id) = face_to_region[face_id as usize] else {
            continue;
        };
        let cycle_hes = collect_face_halfedges(arena, face_id)?;
        let drefs = trace_face_chains(
            arena,
            &cycle_hes,
            &is_node,
            &vertex_to_node,
            &face_to_region,
            &mut canon_map,
            &mut chains,
        )?;
        if face.is_hole {
            regions[region_id].holes.push(drefs);
        } else {
            regions[region_id].outer = drefs;
        }
    }

    assign_parent_regions(&mut regions, &chains);

    Ok(VectorGraph {
        width: raster.width,
        height: raster.height,
        palette: raster.palette.clone(),
        nodes,
        chains,
        regions,
        ..VectorGraph::default()
    })
}

fn collect_face_halfedges(arena: &Arena, face_id: u32) -> Result<Vec<u32>, ContourError> {
    let start = arena.face(face_id)?.halfedge;
    if is_null(start) {
        return Err(ContourError::Topology(format!(
            "face {face_id} has no halfedge"
        )));
    }
    let limit = arena.halfedges.len();
    let mut hes = Vec::new();
    let mut cursor = start;
    loop {
        hes.push(cursor);
        cursor = arena.halfedge(cursor)?.next;
        if cursor == start {
            break;
        }
        if hes.len() > limit {
            return Err(ContourError::Topology(format!(
                "face {face_id} cycle unclosed"
            )));
        }
    }
    Ok(hes)
}

fn trace_face_chains(
    arena: &Arena,
    cycle_hes: &[u32],
    is_node: &[bool],
    vertex_to_node: &[usize],
    face_to_region: &[Option<usize>],
    canon_map: &mut BTreeMap<u32, usize>,
    chains: &mut Vec<GraphChain>,
) -> Result<Vec<DirectedChainRef>, ContourError> {
    let n = cycle_hes.len();
    let start_pos = cycle_hes
        .iter()
        .position(|&h| is_node[arena.halfedges[h as usize].origin as usize])
        .ok_or_else(|| ContourError::Topology("cycle missing anchor node".to_string()))?;

    let mut drefs = Vec::new();
    let mut offset = 0;
    while offset < n {
        let first_he = cycle_hes[(start_pos + offset) % n];
        let start_v = arena.halfedges[first_he as usize].origin as usize;
        let start_node = vertex_to_node[start_v];
        let mut samples = vec![Point2D::new(
            arena.vertices[start_v].x,
            arena.vertices[start_v].y,
        )];
        let mut last_he = first_he;
        loop {
            offset += 1;
            let tv = arena.halfedges[last_he as usize].target as usize;
            samples.push(Point2D::new(arena.vertices[tv].x, arena.vertices[tv].y));
            if is_node[tv] || offset >= n {
                break;
            }
            last_he = cycle_hes[(start_pos + offset) % n];
        }
        let twin_start = arena.halfedges[last_he as usize].twin;
        let twin_face = arena.halfedges[twin_start as usize].face as usize;
        let (canon_key, reversed) = if arena.faces[twin_face].is_exterior || first_he < twin_start {
            (first_he, false)
        } else {
            (twin_start, true)
        };
        let chain_id = if let Some(&id) = canon_map.get(&canon_key) {
            id
        } else {
            let id = chains.len();
            canon_map.insert(canon_key, id);
            let end_node = vertex_to_node[arena.halfedges[last_he as usize].target as usize];
            let my_reg = face_to_region[arena.halfedges[first_he as usize].face as usize];
            let twin_reg = face_to_region[twin_face];
            let (s_node, e_node, c_samples, left_r, right_r) = if reversed {
                samples.reverse();
                (end_node, start_node, samples, twin_reg, my_reg)
            } else {
                (start_node, end_node, samples, my_reg, twin_reg)
            };
            chains.push(GraphChain {
                id,
                start_node: s_node,
                end_node: e_node,
                samples: c_samples,
                left_region: left_r,
                right_region: right_r,
                ..Default::default()
            });
            id
        };
        drefs.push(DirectedChainRef { chain_id, reversed });
    }
    Ok(drefs)
}

#[cfg(test)]
#[path = "graph_export_tests.rs"]
mod tests;
