//! Kopf-Lischinski (SIGGRAPH 2011) Voronoi pixel-art depixelizer.

use crate::depixelize_voronoi::build_voronoi_graph;
use crate::error::ContourError;
use crate::validate;
use kurva_types::{ColorRgb, IndexedRaster, VectorGraph, TRANSPARENT_INDEX};

/// Depixelizes a native or integer-upscaled pixel-art [`IndexedRaster`] into a
/// watertight [`VectorGraph`] using Kopf-Lischinski similarity resolution and Voronoi reshaping.
pub fn depixelize_to_vector_graph(
    raster: &IndexedRaster,
    upscale_factor: usize,
) -> Result<VectorGraph, ContourError> {
    validate(raster)?;
    let orig_w = raster.width;
    let orig_h = raster.height;
    let factor = upscale_factor.max(1);
    let native = if factor > 1 && orig_w.is_multiple_of(factor) && orig_h.is_multiple_of(factor) {
        downsample_raster(raster, factor)
    } else {
        raster.clone()
    };

    let diags = resolve_diagonal_crossings(&native);
    let effective_scale = if native.width < orig_w && factor > 1 {
        factor
    } else {
        1
    };
    build_voronoi_graph(&native, &diags, effective_scale, orig_w, orig_h)
}

pub(crate) fn downsample_raster(raster: &IndexedRaster, factor: usize) -> IndexedRaster {
    let nw = raster.width / factor;
    let nh = raster.height / factor;
    let mid = factor / 2;
    let mut indices = Vec::with_capacity(nw * nh);
    for by in 0..nh {
        for bx in 0..nw {
            let mut counts = [0u32; 256];
            let center = raster.indices[(by * factor + mid) * raster.width + (bx * factor + mid)];
            let mut best_idx = center;
            let mut best_count = 0u32;
            for dy in 0..factor {
                let row = (by * factor + dy) * raster.width;
                for dx in 0..factor {
                    let idx = raster.indices[row + bx * factor + dx];
                    let c = &mut counts[idx as usize];
                    *c += 1;
                    if *c > best_count || (*c == best_count && idx == center) {
                        best_count = *c;
                        best_idx = idx;
                    }
                }
            }
            indices.push(best_idx);
        }
    }
    IndexedRaster::new(nw, nh, raster.palette.clone(), indices).unwrap_or_else(|| raster.clone())
}

#[inline]
fn yuv_similar(a: ColorRgb, b: ColorRgb) -> bool {
    let (r1, g1, b1) = (f32::from(a.r), f32::from(a.g), f32::from(a.b));
    let (r2, g2, b2) = (f32::from(b.r), f32::from(b.g), f32::from(b.b));
    let y1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1;
    let u1 = -0.14713 * r1 - 0.28886 * g1 + 0.436 * b1;
    let v1 = 0.615 * r1 - 0.51499 * g1 - 0.10001 * b1;
    let y2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2;
    let u2 = -0.14713 * r2 - 0.28886 * g2 + 0.436 * b2;
    let v2 = 0.615 * r2 - 0.51499 * g2 - 0.10001 * b2;
    (y1 - y2).abs() <= 48.0 && (u1 - u2).abs() <= 7.0 && (v1 - v2).abs() <= 6.0
}

#[inline]
pub(crate) fn pixels_similar(raster: &IndexedRaster, p1: usize, p2: usize) -> bool {
    let i1 = raster.indices[p1];
    let i2 = raster.indices[p2];
    if i1 == TRANSPARENT_INDEX || i2 == TRANSPARENT_INDEX {
        return i1 == i2;
    }
    if i1 == i2 {
        return true;
    }
    match (
        raster.palette.get(i1 as usize),
        raster.palette.get(i2 as usize),
    ) {
        (Some(&c1), Some(&c2)) => yuv_similar(c1, c2),
        _ => false,
    }
}

/// Resolves 2x2 diagonal crossings (`0` = none, `1` = `\`, `2` = `/`).
pub(crate) fn resolve_diagonal_crossings(raster: &IndexedRaster) -> Vec<u8> {
    let w = raster.width;
    let h = raster.height;
    let mut diags = vec![0u8; w * h];
    if w < 2 || h < 2 {
        return diags;
    }

    for y in 0..(h - 1) {
        for x in 0..(w - 1) {
            let tl = y * w + x;
            let tr = tl + 1;
            let bl = tl + w;
            let br = bl + 1;

            let d1 = raster.indices[tl] != TRANSPARENT_INDEX
                && raster.indices[br] != TRANSPARENT_INDEX
                && pixels_similar(raster, tl, br);
            let d2 = raster.indices[tr] != TRANSPARENT_INDEX
                && raster.indices[bl] != TRANSPARENT_INDEX
                && pixels_similar(raster, tr, bl);

            if !d1 && !d2 {
                continue;
            }
            if d1 && !d2 {
                if !pixels_similar(raster, tl, tr) && !pixels_similar(raster, tl, bl) {
                    diags[tl] = 1;
                }
                continue;
            }
            if d2 && !d1 {
                if !pixels_similar(raster, tr, tl) && !pixels_similar(raster, tr, br) {
                    diags[tl] = 2;
                }
                continue;
            }

            // Both diagonals match: if horizontal/vertical neighbors also match, skip diagonal.
            if pixels_similar(raster, tl, tr) || pixels_similar(raster, tl, bl) {
                continue;
            }
            diags[tl] = break_crossing_tie(raster, x, y);
        }
    }
    diags
}

fn break_crossing_tie(raster: &IndexedRaster, x: usize, y: usize) -> u8 {
    let w = raster.width;
    let tl = y * w + x;
    let tr = tl + 1;
    let bl = tl + w;
    let br = bl + 1;

    // 1. Curves heuristic: trace connected curve length along d1 vs d2.
    let c1 = curve_length(raster, x, y, x + 1, y + 1);
    let c2 = curve_length(raster, x + 1, y, x, y + 1);
    if c1 != c2 {
        return if c1 > c2 { 1 } else { 2 };
    }

    // 2. Sparse pixels heuristic: smaller local 7x7 component wins.
    let s1 = local_component_size(raster, x, y, 3);
    let s2 = local_component_size(raster, x + 1, y, 3);
    if s1 != s2 {
        return if s1 < s2 { 1 } else { 2 };
    }

    // 3. Islands heuristic: protect valence-1 isolated endpoints.
    let v1 = pixel_valence(raster, x, y).min(pixel_valence(raster, x + 1, y + 1));
    let v2 = pixel_valence(raster, x + 1, y).min(pixel_valence(raster, x, y + 1));
    if v1 != v2 {
        return if v1 < v2 { 1 } else { 2 };
    }

    // Deterministic tie-breaker by palette index.
    if raster.indices[tl] <= raster.indices[tr] && raster.indices[br] <= raster.indices[bl] {
        1
    } else {
        2
    }
}

fn pixel_valence(raster: &IndexedRaster, x: usize, y: usize) -> usize {
    let w = raster.width as isize;
    let h = raster.height as isize;
    let p = y * raster.width + x;
    let mut deg = 0usize;
    for dy in -1..=1_isize {
        for dx in -1..=1_isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0 && nx < w && ny >= 0 && ny < h {
                let q = ny as usize * raster.width + nx as usize;
                if pixels_similar(raster, p, q) {
                    deg += 1;
                }
            }
        }
    }
    deg
}

fn trace_valence2_arm(
    raster: &IndexedRaster,
    start: usize,
    came_from: usize,
    visited: &mut std::collections::BTreeSet<usize>,
) -> usize {
    const MAX_CHAIN_TRACE: usize = 256;
    let w = raster.width as isize;
    let h = raster.height as isize;
    let mut prev = came_from;
    let mut curr = start;
    let mut len = 0usize;

    for _ in 0..MAX_CHAIN_TRACE {
        let cx = (curr % raster.width) as isize;
        let cy = (curr / raster.width) as isize;
        let mut next_cand: Option<usize> = None;
        let mut deg_excl_prev = 0usize;
        for dy in -1..=1_isize {
            for dx in -1..=1_isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (nx, ny) = (cx + dx, cy + dy);
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    let nidx = ny as usize * raster.width + nx as usize;
                    if nidx != prev && pixels_similar(raster, curr, nidx) {
                        deg_excl_prev += 1;
                        if next_cand.is_none() {
                            next_cand = Some(nidx);
                        }
                    }
                }
            }
        }
        // Only continue tracing through true valence-2 curve vertices (prev + 1 next).
        if deg_excl_prev != 1 {
            break;
        }
        let Some(next) = next_cand else {
            break;
        };
        if !visited.insert(next) {
            break;
        }
        len += 1;
        prev = curr;
        curr = next;
    }
    len
}

fn curve_length(raster: &IndexedRaster, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let w = raster.width;
    let p0 = y0 * w + x0;
    let p1 = y1 * w + x1;
    let mut visited = std::collections::BTreeSet::new();
    visited.insert(p0);
    visited.insert(p1);
    let len0 = trace_valence2_arm(raster, p0, p1, &mut visited);
    let len1 = trace_valence2_arm(raster, p1, p0, &mut visited);
    2 + len0 + len1
}

fn local_component_size(raster: &IndexedRaster, cx: usize, cy: usize, rad: isize) -> usize {
    let w = raster.width as isize;
    let h = raster.height as isize;
    let center = cy * raster.width + cx;
    let mut count = 0usize;
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && nx < w && ny >= 0 && ny < h {
                let nidx = ny as usize * raster.width + nx as usize;
                if pixels_similar(raster, center, nidx) {
                    count += 1;
                }
            }
        }
    }
    count
}

#[cfg(test)]
#[path = "depixelize_tests.rs"]
mod tests;
