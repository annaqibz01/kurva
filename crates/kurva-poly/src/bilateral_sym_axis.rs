//! Oklab luminance autocorrelation axis estimator for bilateral symmetry.

use kurva_types::VectorGraph;

use crate::micro_corner::chain_oklab_contrast;

const GRID_SIZE: usize = 48;
const AXIS_SEARCH_STEPS: usize = 25;
const AXIS_REL_RANGE: f64 = 0.15;
const MIN_GLOBAL_CORR: f64 = 0.78;

/// Estimates the dominant vertical mirror axis `x = x_sym` within +/-15% of canvas
/// center via Oklab luminance autocorrelation (`corr > 0.78`).
pub(crate) fn estimate_symmetry_axis(graph: &VectorGraph) -> Option<f64> {
    if graph.chains.is_empty() {
        return None;
    }
    let (w, h) = canvas_bounds(graph);
    if !w.is_finite() || !h.is_finite() || w <= 1.0 || h <= 1.0 {
        return None;
    }
    let grid = build_luminance_grid(graph, w, h);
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

fn canvas_bounds(graph: &VectorGraph) -> (f64, f64) {
    if graph.width > 0 && graph.height > 0 {
        return (graph.width as f64, graph.height as f64);
    }
    let (mut mx, mut my) = (0.0_f64, 0.0_f64);
    for n in &graph.nodes {
        mx = mx.max(n.pos.x);
        my = my.max(n.pos.y);
    }
    (mx, my)
}

fn build_luminance_grid(graph: &VectorGraph, w: f64, h: f64) -> Vec<f64> {
    let mut grid = vec![0.0_f64; GRID_SIZE * GRID_SIZE];
    for chain in &graph.chains {
        let weight = chain_oklab_contrast(graph, chain).max(0.25);
        for seg in chain.samples.windows(2) {
            let steps = ((seg[0].distance(seg[1]) * 2.0).ceil() as usize).clamp(1, 32);
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let gx = (((seg[0].x + t * (seg[1].x - seg[0].x)) / w) * (GRID_SIZE - 1) as f64)
                    .round() as isize;
                let gy = (((seg[0].y + t * (seg[1].y - seg[0].y)) / h) * (GRID_SIZE - 1) as f64)
                    .round() as isize;
                for dy in -1..=1_isize {
                    for dx in -1..=1_isize {
                        let (nx, ny) = (gx + dx, gy + dy);
                        if nx >= 0 && nx < GRID_SIZE as isize && ny >= 0 && ny < GRID_SIZE as isize
                        {
                            let falloff = if dx == 0 && dy == 0 { 1.0 } else { 0.45 };
                            grid[ny as usize * GRID_SIZE + nx as usize] += weight * falloff;
                        }
                    }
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
