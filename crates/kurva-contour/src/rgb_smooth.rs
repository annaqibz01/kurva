//! Corner-preserving bounded tangential Laplacian smoothing for 2-material chains.

use crate::arena::{is_null, Arena};
use crate::error::ContourError;
use crate::rgb_subpixel::VertexStar;

/// Maximum cumulative displacement from initial/RGB-shifted anchor after smoothing.
const MAX_SMOOTH_RADIUS: f64 = 0.48;
/// Number of tangential Laplacian smoothing passes on unlocked 2-material chains.
const SMOOTH_PASSES: usize = 6;
/// Cosine threshold for a geometric corner anchor (`turning angle >= 40 deg`, `cos <= 0.7660`).
const CORNER_COS_THRESHOLD: f64 = 0.7660;

#[inline]
fn turn_cosine(p0: (f64, f64), v: (f64, f64), p1: (f64, f64)) -> f64 {
    let in_x = v.0 - p0.0;
    let in_y = v.1 - p0.1;
    let out_x = p1.0 - v.0;
    let out_y = p1.1 - v.1;
    let in_sq = in_x * in_x + in_y * in_y;
    let out_sq = out_x * out_x + out_y * out_y;
    if in_sq <= 1.0e-12 || out_sq <= 1.0e-12 {
        return -1.0;
    }
    (in_x * out_x + in_y * out_y) / (in_sq * out_sq).sqrt()
}

#[inline]
fn is_turning_corner(p0: (f64, f64), v: (f64, f64), p1: (f64, f64)) -> bool {
    turn_cosine(p0, v, p1) <= CORNER_COS_THRESHOLD
}

fn step_along_chain(
    arena: &Arena,
    stars: &[VertexStar],
    from_idx: usize,
    prev_idx: usize,
) -> Option<usize> {
    let star = &stars[from_idx];
    if star.is_locked() || star.outgoing.len() != 2 {
        return None;
    }
    let t0 = arena.halfedge(star.outgoing[0]).ok()?.target as usize;
    let t1 = arena.halfedge(star.outgoing[1]).ok()?.target as usize;
    if t0 == prev_idx && t1 != prev_idx {
        Some(t1)
    } else if t1 == prev_idx && t0 != prev_idx {
        Some(t0)
    } else {
        None
    }
}

pub(crate) fn smooth_chains(
    arena: &mut Arena,
    stars: &[VertexStar],
    anchors: &[(f64, f64)],
    max_x: f64,
    max_y: f64,
) -> Result<(), ContourError> {
    let mut corner_locked = vec![false; arena.vertices.len()];
    for (v_idx, (vertex, star)) in arena.vertices.iter().zip(stars.iter()).enumerate() {
        if is_null(vertex.outgoing_halfedge) || star.is_locked() || star.outgoing.len() != 2 {
            continue;
        }
        if vertex.x <= 0.0 || vertex.x >= max_x || vertex.y <= 0.0 || vertex.y >= max_y {
            continue;
        }
        let n0 = arena.halfedge(star.outgoing[0])?.target as usize;
        let n1 = arena.halfedge(star.outgoing[1])?.target as usize;
        let cos1 = turn_cosine(anchors[n0], anchors[v_idx], anchors[n1]);
        let mut locked = cos1 <= CORNER_COS_THRESHOLD;
        if !locked && cos1 <= 0.90 {
            if let (Some(nn0), Some(nn1)) = (
                step_along_chain(arena, stars, n0, v_idx),
                step_along_chain(arena, stars, n1, v_idx),
            ) {
                locked = is_turning_corner(anchors[nn0], anchors[v_idx], anchors[nn1]);
            }
        }
        corner_locked[v_idx] = locked;
    }

    let mut updates: Vec<(u32, f64, f64)> = Vec::new();
    for _ in 0..SMOOTH_PASSES {
        updates.clear();
        for (v_idx, (vertex, star)) in arena.vertices.iter().zip(stars.iter()).enumerate() {
            if corner_locked[v_idx]
                || is_null(vertex.outgoing_halfedge)
                || star.is_locked()
                || star.outgoing.len() != 2
            {
                continue;
            }
            if vertex.x <= 0.0 || vertex.x >= max_x || vertex.y <= 0.0 || vertex.y >= max_y {
                continue;
            }
            let n0 = arena.halfedge(star.outgoing[0])?.target;
            let n1 = arena.halfedge(star.outgoing[1])?.target;
            let p0 = arena.vertex(n0)?;
            let p1 = arena.vertex(n1)?;
            let cos_turn = turn_cosine((p0.x, p0.y), (vertex.x, vertex.y), (p1.x, p1.y));
            let blend = if cos_turn < 0.96 { 0.25 } else { 0.5 };
            let sx = vertex.x + blend * (0.5 * (p0.x + p1.x) - vertex.x);
            let sy = vertex.y + blend * (0.5 * (p0.y + p1.y) - vertex.y);
            let (ax, ay) = anchors[v_idx];
            let dx = sx - ax;
            let dy = sy - ay;
            let dist = dx.hypot(dy);
            let (cx, cy) = if dist > MAX_SMOOTH_RADIUS {
                let scale = MAX_SMOOTH_RADIUS / dist;
                (ax + dx * scale, ay + dy * scale)
            } else {
                (sx, sy)
            };
            let handle = u32::try_from(v_idx).map_err(|_| {
                ContourError::Topology("vertex arena exhausted 32-bit handles".into())
            })?;
            updates.push((handle, cx, cy));
        }
        for &(handle, cx, cy) in &updates {
            let vertex = arena.vertex_mut(handle)?;
            vertex.x = cx;
            vertex.y = cy;
        }
    }
    Ok(())
}
