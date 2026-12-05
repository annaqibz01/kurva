//! Contrast-sensitive discrete Iterated Conditional Modes (ICM) cleanup.

use crate::alpha::TRANSPARENT_INDEX;
use crate::gradient::GradientMap;
use crate::region::dist_sq_oklab;

/// Number of deterministic ICM sweeps.
const ICM_PASSES: usize = 2;

/// Base Potts smoothness weight balancing data fidelity against speckle removal.
const BASE_LAMBDA: f32 = 0.004;

/// Squared Oklab distance below which an assigned pixel is never overwritten by ICM.
const PROTECT_DATA_SQ: f32 = 0.0025;

/// Contrast sensitivity denominator `2 * sigma^2` in Oklab space.
const TWO_SIGMA_SQ: f32 = 2.0 * 0.04 * 0.04;

/// Minimum connected-component area preserved without thin-stroke or high-contrast dot support.
const MIN_COMPONENT_AREA: usize = 3;

/// Runs deterministic 8-connected contrast-sensitive ICM over the index map.
///
/// Suppresses isolated compression speckles inside flat fills while preserving
/// transparent boundaries, sharp corners, typography counters, and 1-2 px thin strokes.
pub fn icm_cleanup(
    lab: &[[f32; 3]],
    palette_lab: &[[f32; 3]],
    grad_map: &GradientMap,
    indices: &mut [u8],
    width: usize,
    height: usize,
    jpeg_noise_score: f32,
) {
    if palette_lab.len() <= 1 || width == 0 || height == 0 {
        return;
    }

    let lambda = if jpeg_noise_score >= 0.00055 {
        BASE_LAMBDA * 1.45
    } else {
        BASE_LAMBDA
    };

    let mut neighbors = Vec::with_capacity(8);
    let mut candidates = Vec::with_capacity(9);

    for _ in 0..ICM_PASSES {
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let curr_label = indices[idx];
                if curr_label == TRANSPARENT_INDEX
                    || grad_map.thin_strokes[idx]
                    || grad_map.protected_valleys[idx]
                    || usize::from(curr_label) >= palette_lab.len()
                    || dist_sq_oklab(lab[idx], palette_lab[usize::from(curr_label)])
                        < PROTECT_DATA_SQ
                {
                    continue;
                }

                neighbors.clear();
                candidates.clear();
                candidates.push(curr_label);

                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(width - 1);
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(height - 1);

                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        if nx == x && ny == y {
                            continue;
                        }
                        let n_idx = ny * width + nx;
                        let n_label = indices[n_idx];
                        if n_label == TRANSPARENT_INDEX || usize::from(n_label) >= palette_lab.len()
                        {
                            continue;
                        }
                        let w = (-dist_sq_oklab(lab[idx], lab[n_idx]) / TWO_SIGMA_SQ).exp();
                        neighbors.push((n_label, w));
                        if !candidates.contains(&n_label) {
                            candidates.push(n_label);
                        }
                    }
                }

                if candidates.len() <= 1 {
                    continue;
                }

                let mut best_label = curr_label;
                let mut best_energy = f32::INFINITY;

                for &cand in &candidates {
                    let data = dist_sq_oklab(lab[idx], palette_lab[usize::from(cand)]);
                    let mut potts = 0.0_f32;
                    for &(n_label, w) in &neighbors {
                        if cand != n_label {
                            potts += w;
                        }
                    }
                    let energy = data + lambda * potts;
                    if energy < best_energy {
                        best_energy = energy;
                        best_label = cand;
                    }
                }

                indices[idx] = best_label;
            }
        }
    }

    despeckle_components(grad_map, indices, width, height);
}

/// Absorbs isolated 1-2 px non-stroke speckles into their most frequent 4-connected neighbor,
/// while protecting `TRANSPARENT_INDEX` and stroke/dot masks.
fn despeckle_components(grad_map: &GradientMap, indices: &mut [u8], width: usize, height: usize) {
    let total = width * height;
    let mut visited = vec![false; total];
    let mut queue = std::collections::VecDeque::new();
    let mut component = Vec::new();
    let mut border_counts: Vec<(u8, usize)> = Vec::new();

    for start in 0..total {
        if visited[start] || indices[start] == TRANSPARENT_INDEX {
            continue;
        }
        let label = indices[start];
        visited[start] = true;
        queue.clear();
        component.clear();
        border_counts.clear();
        queue.push_back(start);

        let mut protected = false;
        while let Some(curr) = queue.pop_front() {
            component.push(curr);
            if grad_map.thin_strokes[curr] || grad_map.protected_valleys[curr] {
                protected = true;
            }
            let x = curr % width;
            let y = curr / width;
            let neighbors = [
                x.checked_sub(1).map(|nx| y * width + nx),
                (x + 1 < width).then(|| y * width + x + 1),
                y.checked_sub(1).map(|ny| ny * width + x),
                (y + 1 < height).then(|| (y + 1) * width + x),
            ];
            for n_idx in neighbors.into_iter().flatten() {
                let n_label = indices[n_idx];
                if n_label == label {
                    if !visited[n_idx] {
                        visited[n_idx] = true;
                        queue.push_back(n_idx);
                    }
                } else if n_label != TRANSPARENT_INDEX {
                    if let Some((_, count)) = border_counts.iter_mut().find(|(c, _)| *c == n_label)
                    {
                        *count += 1;
                    } else {
                        border_counts.push((n_label, 1));
                    }
                }
            }
        }

        if component.len() >= MIN_COMPONENT_AREA || protected || border_counts.is_empty() {
            continue;
        }
        let replacement = border_counts
            .iter()
            .copied()
            .max_by(|&(la, ca), &(lb, cb)| ca.cmp(&cb).then_with(|| lb.cmp(&la)))
            .map_or(label, |(l, _)| l);

        for &p in &component {
            indices[p] = replacement;
        }
    }
}
