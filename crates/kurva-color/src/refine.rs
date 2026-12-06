//! Contrast-sensitive discrete Iterated Conditional Modes (ICM) cleanup.

use crate::alpha::TRANSPARENT_INDEX;
use crate::gradient::{GradientMap, PixelKind};
use crate::refine_components::{absorb_small_components, despeckle_components};
use crate::region::dist_sq_oklab;

/// Number of deterministic ICM sweeps.
const ICM_PASSES: usize = 2;

/// Base Potts smoothness weight balancing data fidelity against speckle removal.
const BASE_LAMBDA: f32 = 0.004;

/// Squared Oklab distance below which an assigned pixel is never overwritten by ICM.
const PROTECT_DATA_SQ: f32 = 0.0025;

/// Contrast sensitivity denominator `2 * sigma^2` in Oklab space.
const TWO_SIGMA_SQ: f32 = 2.0 * 0.04 * 0.04;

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
        if !run_icm_sweep(
            lab,
            palette_lab,
            grad_map,
            indices,
            width,
            height,
            lambda,
            &mut neighbors,
            &mut candidates,
        ) {
            break;
        }
    }

    despeckle_components(grad_map, indices, width, height);
    absorb_small_components(
        palette_lab,
        grad_map,
        indices,
        width,
        height,
        jpeg_noise_score,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_icm_sweep(
    lab: &[[f32; 3]],
    palette_lab: &[[f32; 3]],
    grad_map: &GradientMap,
    indices: &mut [u8],
    width: usize,
    height: usize,
    lambda: f32,
    neighbors: &mut Vec<(u8, f32)>,
    candidates: &mut Vec<u8>,
) -> bool {
    let mut changed = false;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let curr_label = indices[idx];
            if curr_label == TRANSPARENT_INDEX
                || grad_map.thin_strokes[idx]
                || grad_map.protected_valleys[idx]
                || usize::from(curr_label) >= palette_lab.len()
                || dist_sq_oklab(lab[idx], palette_lab[usize::from(curr_label)]) < PROTECT_DATA_SQ
            {
                continue;
            }
            if let Some(best) = best_icm_candidate(
                lab,
                palette_lab,
                grad_map.kinds[idx] == PixelKind::Transition,
                indices,
                (x, y),
                (width, height),
                curr_label,
                lambda,
                neighbors,
                candidates,
            ) {
                indices[idx] = best;
                changed = true;
            }
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn best_icm_candidate(
    lab: &[[f32; 3]],
    palette_lab: &[[f32; 3]],
    is_transition: bool,
    indices: &[u8],
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    curr_label: u8,
    lambda: f32,
    neighbors: &mut Vec<(u8, f32)>,
    candidates: &mut Vec<u8>,
) -> Option<u8> {
    let idx = y * width + x;
    neighbors.clear();
    candidates.clear();
    candidates.push(curr_label);

    for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
        for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
            if nx == x && ny == y {
                continue;
            }
            let n_idx = ny * width + nx;
            let n_label = indices[n_idx];
            if n_label == TRANSPARENT_INDEX || usize::from(n_label) >= palette_lab.len() {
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
        return None;
    }

    let mut best_label = curr_label;
    let mut best_energy = f32::INFINITY;

    for &cand in candidates.iter() {
        if is_transition && cand != curr_label && candidates.len() >= 3 {
            let cand_votes = neighbors.iter().filter(|&&(nl, _)| nl == cand).count();
            if cand_votes < 5 && is_collinear_middle(cand, candidates, palette_lab) {
                continue;
            }
        }
        let data = dist_sq_oklab(lab[idx], palette_lab[usize::from(cand)]);
        let mut potts = 0.0_f32;
        for &(n_label, w) in neighbors.iter() {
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

    (best_label != curr_label).then_some(best_label)
}

#[inline]
fn is_collinear_middle(cand: u8, candidates: &[u8], palette_lab: &[[f32; 3]]) -> bool {
    let c = palette_lab[usize::from(cand)];
    for (i, &la) in candidates.iter().enumerate() {
        if la == cand {
            continue;
        }
        let a = palette_lab[usize::from(la)];
        for &lb in &candidates[(i + 1)..] {
            if lb == cand {
                continue;
            }
            let b = palette_lab[usize::from(lb)];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if ab_sq < 0.02 {
                continue;
            }
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let proj = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_sq;
            if !(0.05..=0.95).contains(&proj) {
                continue;
            }
            let interp = [
                a[0] + proj * ab[0],
                a[1] + proj * ab[1],
                a[2] + proj * ab[2],
            ];
            if dist_sq_oklab(c, interp) <= 0.015 * ab_sq {
                return true;
            }
        }
    }
    false
}
