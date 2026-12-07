//! Oklab luminance autocorrelation axis estimator for Bezier bilateral symmetry.

use kurva_types::{IndexedRaster, VectorGraph};

use crate::contrast_fairing::{chain_delta_l, oklab_luminance};

const GRID_SIZE: usize = 48;
const AXIS_SEARCH_STEPS: usize = 25;
const AXIS_REL_RANGE: f64 = 0.15;
const MIN_GLOBAL_CORR: f64 = 0.78;

/// Estimates the dominant vertical mirror axis `x = x_sym` within +/-15% of canvas
/// center via Oklab luminance autocorrelation (`corr > 0.78`).
pub(crate) fn estimate_axis(graph: &VectorGraph, raster: Option<&IndexedRaster>) -> Option<f64> {
    let (grid, w) = if let Some(r) = raster {
        if r.width < 2 || r.height < 2 || r.indices.len() != r.width * r.height {
            return None;
        }
        (build_raster_grid(r), r.width as f64)
    } else {
        if graph.chains.is_empty() || graph.width < 2 || graph.height < 2 {
            return None;
        }
        (
            build_graph_grid(graph, graph.width as f64, graph.height as f64),
            graph.width as f64,
        )
    };
    let (center, max_off) = (0.5 * w, AXIS_REL_RANGE * w);
    let (mut best_x, mut best_corr) = (center, f64::NEG_INFINITY);
    for s in 0..AXIS_SEARCH_STEPS {
        let frac = (s as f64 / (AXIS_SEARCH_STEPS - 1) as f64) * 2.0 - 1.0;
        let x_sym = center + frac * max_off;
        let corr = grid_mirror_corr(&grid, x_sym, w);
        if corr.is_finite() && corr > best_corr {
            best_corr = corr;
            best_x = x_sym;
        }
    }
    (best_corr > MIN_GLOBAL_CORR).then_some(best_x)
}

fn build_raster_grid(r: &IndexedRaster) -> Vec<f64> {
    let pal_l: Vec<f64> = r.palette.iter().map(|&c| oklab_luminance(c)).collect();
    let mut grid = vec![0.0_f64; GRID_SIZE * GRID_SIZE];
    for gy in 0..GRID_SIZE {
        let py = (gy * (r.height - 1)) / (GRID_SIZE - 1);
        for gx in 0..GRID_SIZE {
            let px = (gx * (r.width - 1)) / (GRID_SIZE - 1);
            grid[gy * GRID_SIZE + gx] = pal_l
                .get(usize::from(r.indices[py * r.width + px]))
                .copied()
                .unwrap_or(1.0);
        }
    }
    grid
}

fn build_graph_grid(graph: &VectorGraph, w: f64, h: f64) -> Vec<f64> {
    let mut grid = vec![0.0_f64; GRID_SIZE * GRID_SIZE];
    for chain in &graph.chains {
        let weight = chain_delta_l(graph, chain).max(0.25);
        for seg in &chain.segments {
            for k in 0..=8 {
                let p = seg.sample(k as f64 / 8.0);
                let gx = ((p.x / w) * (GRID_SIZE - 1) as f64).round() as isize;
                let gy = ((p.y / h) * (GRID_SIZE - 1) as f64).round() as isize;
                if gx >= 0 && gx < GRID_SIZE as isize && gy >= 0 && gy < GRID_SIZE as isize {
                    grid[gy as usize * GRID_SIZE + gx as usize] += weight;
                }
            }
        }
    }
    grid
}

fn grid_mirror_corr(grid: &[f64], x_sym: f64, w: f64) -> f64 {
    let x_sym_g = (x_sym / w) * (GRID_SIZE - 1) as f64;
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for y in 0..GRID_SIZE {
        for x in 0..GRID_SIZE {
            let mx = (2.0 * x_sym_g - x as f64).round() as isize;
            if mx < 0 || mx >= GRID_SIZE as isize {
                continue;
            }
            let (va, vb) = (grid[y * GRID_SIZE + x], grid[y * GRID_SIZE + mx as usize]);
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
    }
    let denom = (na * nb).sqrt();
    if denom <= 1.0e-12 {
        0.0
    } else {
        dot / denom
    }
}

pub(crate) fn sync_segment_endpoints(graph: &mut VectorGraph) {
    for chain in &graph.chains {
        if graph.nodes[chain.start_node].valence < 3 {
            if let Some(first) = chain.segments.first() {
                graph.nodes[chain.start_node].pos = first.p0;
            }
        }
        if graph.nodes[chain.end_node].valence < 3 {
            if let Some(last) = chain.segments.last() {
                graph.nodes[chain.end_node].pos = last.p3;
            }
        }
    }
    for chain in &mut graph.chains {
        let (s_pos, e_pos) = (
            graph.nodes[chain.start_node].pos,
            graph.nodes[chain.end_node].pos,
        );
        if let Some(first) = chain.segments.first_mut() {
            first.p0 = s_pos;
        }
        if let Some(last) = chain.segments.last_mut() {
            last.p3 = e_pos;
        }
    }
}
