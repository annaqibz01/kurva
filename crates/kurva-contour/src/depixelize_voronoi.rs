//! Dual Voronoi cell extraction for pixel-art depixelization.

use crate::depixelize_graph::{assemble_graph, QPt};
use crate::error::ContourError;
use kurva_types::{ColorRgb, IndexedRaster, VectorGraph, TRANSPARENT_INDEX};
use std::collections::{BTreeMap, BTreeSet};

/// Builds a watertight [`VectorGraph`] from the resolved pixel-art similarity graph.
pub(crate) fn build_voronoi_graph(
    raster: &IndexedRaster,
    diags: &[u8],
    scale: usize,
    orig_w: usize,
    orig_h: usize,
) -> Result<VectorGraph, ContourError> {
    let w = raster.width;
    let h = raster.height;
    let region_of = label_connected_regions(raster, diags);
    let region_count = region_of
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |m| m + 1);
    let mut region_colors = vec![ColorRgb::new(0, 0, 0); region_count];
    for (idx, &rid) in region_of.iter().enumerate() {
        if let Some(r) = rid {
            let c = raster.indices[idx] as usize;
            region_colors[r] = raster
                .palette
                .get(c)
                .copied()
                .unwrap_or(ColorRgb::new(0, 0, 0));
        }
    }

    let mut edge_set: BTreeSet<(QPt, QPt)> = BTreeSet::new();
    let mut half_edges: BTreeMap<(QPt, QPt), (Option<usize>, Option<usize>)> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let Some(rid) = region_of[y * w + x] else {
                continue;
            };
            let poly = pixel_voronoi_cell(x, y, w, h, diags);
            for win in poly.windows(2) {
                let (a, b) = (win[0], win[1]);
                if a == b {
                    continue;
                }
                if edge_set.remove(&(b, a)) {
                    if let Some((l_prev, _)) = half_edges.get(&(b, a)).copied() {
                        if l_prev != Some(rid) {
                            edge_set.insert((b, a));
                            half_edges.insert((b, a), (l_prev, Some(rid)));
                            half_edges.insert((a, b), (Some(rid), l_prev));
                            edge_set.insert((a, b));
                        } else {
                            half_edges.remove(&(b, a));
                        }
                    }
                } else {
                    edge_set.insert((a, b));
                    half_edges.insert((a, b), (Some(rid), None));
                }
            }
        }
    }

    assemble_graph(
        &half_edges,
        &region_colors,
        &raster.palette,
        scale,
        orig_w,
        orig_h,
    )
}

fn label_connected_regions(raster: &IndexedRaster, diags: &[u8]) -> Vec<Option<usize>> {
    let w = raster.width;
    let h = raster.height;
    let mut labels = vec![None; w * h];
    let mut next_id = 0usize;
    let mut stack = Vec::new();

    for start in 0..(w * h) {
        let pal = raster.indices[start];
        if pal == TRANSPARENT_INDEX || labels[start].is_some() {
            continue;
        }
        let id = next_id;
        next_id += 1;
        labels[start] = Some(id);
        stack.push(start);

        while let Some(idx) = stack.pop() {
            let (x, y) = (idx % w, idx / w);
            let mut try_push = |nx: usize, ny: usize| {
                let nidx = ny * w + nx;
                if labels[nidx].is_none() && raster.indices[nidx] == pal {
                    labels[nidx] = Some(id);
                    stack.push(nidx);
                }
            };
            if x > 0 {
                try_push(x - 1, y);
            }
            if x + 1 < w {
                try_push(x + 1, y);
            }
            if y > 0 {
                try_push(x, y - 1);
            }
            if y + 1 < h {
                try_push(x, y + 1);
            }
            if x + 1 < w && y + 1 < h && diags[y * w + x] == 1 {
                try_push(x + 1, y + 1);
            }
            if x > 0 && y > 0 && diags[(y - 1) * w + (x - 1)] == 1 {
                try_push(x - 1, y - 1);
            }
            if x + 1 < w && y > 0 && diags[(y - 1) * w + x] == 2 {
                try_push(x + 1, y - 1);
            }
            if x > 0 && y + 1 < h && diags[y * w + (x - 1)] == 2 {
                try_push(x - 1, y + 1);
            }
        }
    }
    labels
}

fn pixel_voronoi_cell(x: usize, y: usize, w: usize, h: usize, diags: &[u8]) -> Vec<QPt> {
    let (qx, qy) = ((x * 4) as i32, (y * 4) as i32);
    let mut pts = Vec::with_capacity(9);
    let tl_d = if x > 0 && y > 0 {
        diags[(y - 1) * w + (x - 1)]
    } else {
        0
    };
    match tl_d {
        1 => {
            pts.push((qx - 1, qy + 1));
            pts.push((qx + 1, qy - 1));
        }
        2 => {
            pts.push((qx + 1, qy + 1));
        }
        _ => {
            pts.push((qx, qy));
        }
    }
    let tr_d = if x + 1 < w && y > 0 {
        diags[(y - 1) * w + x]
    } else {
        0
    };
    match tr_d {
        1 => {
            pts.push((qx + 3, qy + 1));
        }
        2 => {
            pts.push((qx + 3, qy - 1));
            pts.push((qx + 5, qy + 1));
        }
        _ => {
            pts.push((qx + 4, qy));
        }
    }
    let br_d = if x + 1 < w && y + 1 < h {
        diags[y * w + x]
    } else {
        0
    };
    match br_d {
        1 => {
            pts.push((qx + 5, qy + 3));
            pts.push((qx + 3, qy + 5));
        }
        2 => {
            pts.push((qx + 3, qy + 3));
        }
        _ => {
            pts.push((qx + 4, qy + 4));
        }
    }
    let bl_d = if x > 0 && y + 1 < h {
        diags[y * w + (x - 1)]
    } else {
        0
    };
    match bl_d {
        1 => {
            pts.push((qx + 1, qy + 3));
        }
        2 => {
            pts.push((qx + 1, qy + 5));
            pts.push((qx - 1, qy + 3));
        }
        _ => {
            pts.push((qx, qy + 4));
        }
    }
    pts.push(pts[0]);
    pts
}
