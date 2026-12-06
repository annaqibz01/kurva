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

fn downsample_raster(raster: &IndexedRaster, factor: usize) -> IndexedRaster {
    let nw = raster.width / factor;
    let nh = raster.height / factor;
    let mid = factor / 2;
    let mut indices = Vec::with_capacity(nw * nh);
    for by in 0..nh {
        let y = by * factor + mid;
        for bx in 0..nw {
            let x = bx * factor + mid;
            indices.push(raster.indices[y * raster.width + x]);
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

            let d1 =
                raster.indices[tl] != TRANSPARENT_INDEX && raster.indices[tl] == raster.indices[br];
            let d2 =
                raster.indices[tr] != TRANSPARENT_INDEX && raster.indices[tr] == raster.indices[bl];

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

fn curve_length(raster: &IndexedRaster, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let w = raster.width;
    let h = raster.height;
    let target = raster.indices[y0 * w + x0];
    let mut visited = Vec::with_capacity(64);
    let mut stack = vec![(x0, y0), (x1, y1)];
    while let Some((cx, cy)) = stack.pop() {
        let idx = cy * w + cx;
        if visited.contains(&idx) || raster.indices[idx] != target {
            continue;
        }
        visited.push(idx);
        if visited.len() >= 64 {
            break;
        }
        for dy in -1..=1_isize {
            for dx in -1..=1_isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let nidx = ny as usize * w + nx as usize;
                    if raster.indices[nidx] == target && !visited.contains(&nidx) {
                        stack.push((nx as usize, ny as usize));
                    }
                }
            }
        }
    }
    visited.len()
}

fn local_component_size(raster: &IndexedRaster, cx: usize, cy: usize, rad: isize) -> usize {
    let w = raster.width as isize;
    let h = raster.height as isize;
    let target = raster.indices[cy * raster.width + cx];
    let mut count = 0usize;
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0
                && nx < w
                && ny >= 0
                && ny < h
                && raster.indices[ny as usize * raster.width + nx as usize] == target
            {
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
#[path = "depixelize_tests.rs"]
mod tests;
