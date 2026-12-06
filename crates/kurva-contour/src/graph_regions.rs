//! Region assembly, hole attachment, and parent hierarchy for VectorGraph export.

use crate::arena::Arena;
use crate::error::ContourError;
use crate::geometry;
use kurva_types::{ColorRgb, FillStyle, GraphChain, GraphRegion, IndexedRaster};

type OuterPoly = (usize, u8, f64, Vec<(f64, f64)>);

pub(crate) fn build_regions(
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

pub(crate) fn assign_parent_regions(regions: &mut [GraphRegion], chains: &[GraphChain]) {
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
