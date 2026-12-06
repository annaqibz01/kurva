//! Direct watertight VectorGraph export from the KARST-v2 cell complex.

use crate::arena::{is_null, Arena};
use crate::error::ContourError;
use crate::{geometry, scanline, subpixel, topology, validate, CAPACITY_CEILING};
use kurva_types::{
    ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, IndexedRaster,
    Point2D, VectorGraph,
};
use std::collections::BTreeMap;

/// Extract a watertight planar [`VectorGraph`] directly from an [`IndexedRaster`].
pub fn extract_vector_graph(raster: &IndexedRaster) -> Result<VectorGraph, ContourError> {
    let expected = validate(raster)?;
    let estimate = expected.min(CAPACITY_CEILING);
    let mut arena = Arena::with_capacity(estimate, estimate.saturating_mul(4), estimate);

    scanline::emit_boundary(&mut arena, raster)?;
    topology::link_rotation(&mut arena)?;
    topology::extract_faces(&mut arena)?;
    subpixel::adjust_vertices(&mut arena, raster)?;
    geometry::classify_faces(&mut arena)?;

    arena_to_vector_graph(&arena, raster)
}

fn arena_to_vector_graph(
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

type OuterPoly = (usize, u8, f64, Vec<(f64, f64)>);

fn build_regions(
    arena: &Arena,
    raster: &IndexedRaster,
) -> Result<(Vec<GraphRegion>, Vec<Option<usize>>), ContourError> {
    let mut regions = Vec::new();
    let mut face_to_region = vec![None; arena.faces.len()];
    let mut outer_polys: Vec<OuterPoly> = Vec::new();
    let mut hole_faces = Vec::new();

    for face_id in 0..arena.faces.len() as u32 {
        let face = *arena.face(face_id)?;
        if face.is_exterior {
            continue;
        }
        if face.is_hole {
            hole_faces.push(face_id);
            continue;
        }
        let id = regions.len();
        face_to_region[face_id as usize] = Some(id);
        let color = raster
            .palette
            .get(face.color_id as usize)
            .copied()
            .unwrap_or(ColorRgb::new(0, 0, 0));
        outer_polys.push((
            id,
            face.color_id,
            face.area.abs(),
            geometry::face_cycle_points(arena, face_id)?,
        ));
        regions.push(GraphRegion {
            id,
            color,
            fill: FillStyle::Solid(color),
            outer: Vec::new(),
            holes: Vec::new(),
            signed_area: face.area,
            parent_region: None,
            shape: None,
        });
    }

    for &hole_fid in &hole_faces {
        let hole_face = *arena.face(hole_fid)?;
        let pts = geometry::face_cycle_points(arena, hole_fid)?;
        let Some(&probe) = pts.first() else { continue };
        let hole_area = hole_face.area.abs();
        let mut best: Option<(usize, f64)> = None;
        for &(rid, rcolor, rarea, ref rpts) in &outer_polys {
            if rarea > hole_area
                && rcolor == hole_face.color_id
                && point_in_poly(probe, rpts)
                && best.is_none_or(|(_, b)| rarea < b)
            {
                best = Some((rid, rarea));
            }
        }
        if best.is_none() {
            for &(rid, _, rarea, ref rpts) in &outer_polys {
                if rarea > hole_area
                    && point_in_poly(probe, rpts)
                    && best.is_none_or(|(_, b)| rarea < b)
                {
                    best = Some((rid, rarea));
                }
            }
        }
        if let Some((rid, _)) = best {
            face_to_region[hole_fid as usize] = Some(rid);
        }
    }
    Ok((regions, face_to_region))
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

fn assign_parent_regions(regions: &mut [GraphRegion], chains: &[GraphChain]) {
    let polys: Vec<Vec<(f64, f64)>> = regions
        .iter()
        .map(|r| {
            r.outer
                .iter()
                .flat_map(|dref| {
                    let c = &chains[dref.chain_id];
                    let iter: Box<dyn Iterator<Item = (f64, f64)>> = if dref.reversed {
                        Box::new(c.samples.iter().rev().skip(1).map(|p| (p.x, p.y)))
                    } else {
                        Box::new(c.samples.iter().skip(1).map(|p| (p.x, p.y)))
                    };
                    iter
                })
                .collect()
        })
        .collect();
    for i in 0..regions.len() {
        let Some(&probe) = polys[i].first() else {
            continue;
        };
        let area_i = regions[i].signed_area.abs();
        let mut best: Option<(usize, f64)> = None;
        for (j, poly_j) in polys.iter().enumerate() {
            let area_j = regions[j].signed_area.abs();
            if i != j
                && area_j > area_i
                && point_in_poly(probe, poly_j)
                && best.is_none_or(|(_, b)| area_j < b)
            {
                best = Some((j, area_j));
            }
        }
        regions[i].parent_region = best.map(|(j, _)| j);
    }
}

fn point_in_poly(pt: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let ((xi, yi), (xj, yj)) = (poly[i], poly[j]);
        if ((yi > pt.1) != (yj > pt.1)) && (pt.0 < (xj - xi) * (pt.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
#[path = "graph_export_tests.rs"]
mod tests;
