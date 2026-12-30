//! Active-set edge-aware MRF/Potts ICM label relaxation in straight sRGB (zero Oklab).

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

use crate::colorspace::{srgb_dist_sq, WorkingBuffer};
use crate::config::ResolvedParams;

const EDGE_LUT_LEN: usize = 512;
const EDGE_SHIFT: u32 = 4;

/// Perform bounded Active-Set Iterated Conditional Modes (ICM) sweeps over the label map.
///
/// Only evaluates boundary pixels (those with at least one differing 8-neighbor) on pass 0,
/// then only pixels adjacent to labels changed in the previous pass. Uses integer sRGB
/// distance with a precomputed exponential edge-weight LUT.
pub fn relax_labels_mrf(
    buf: &WorkingBuffer,
    palette_rgb: &[ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    params: &ResolvedParams,
) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();
    if w < 3 || h < 3 || palette_rgb.len() <= 1 || params.mrf_beta <= 0.0 || n == 0 {
        return;
    }

    let pal: Vec<[u8; 3]> = palette_rgb.iter().map(|c| [c.r, c.g, c.b]).collect();
    // Scale Oklab-calibrated beta and edge_sigma into normalized [0, 1] sRGB distance^2 units.
    let beta_srgb = params.mrf_beta * 2.2;
    let sigma_srgb = (params.mrf_edge_sigma * 280.0).clamp(4.0, 48.0);
    let edge_lut = build_edge_lut(sigma_srgb);

    // Seed active set strictly with opaque boundary pixels.
    let mut active = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let cur = indices[idx];
            if cur == TRANSPARENT_INDEX || stroke_mask[idx] {
                continue;
            }
            if is_boundary_8n(x, y, w, h, indices, cur) {
                active.push(idx as u32);
            }
        }
    }

    if active.is_empty() {
        return;
    }

    let mut queued = vec![false; n];
    let mut next_active = Vec::new();
    let mut changes: Vec<(usize, u8)> = Vec::new();

    for _ in 0..params.mrf_max_iters {
        changes.clear();
        for &idx_u32 in &active {
            let idx = idx_u32 as usize;
            let cur = indices[idx];
            if cur == TRANSPARENT_INDEX || stroke_mask[idx] {
                continue;
            }
            let x = idx % w;
            let y = idx / w;
            let best = best_label_icm_srgb(x, y, w, h, buf, &pal, indices, beta_srgb, &edge_lut);
            if best != cur {
                changes.push((idx, best));
            }
        }

        if changes.is_empty() {
            break;
        }

        next_active.clear();
        for &(idx, new_lbl) in &changes {
            indices[idx] = new_lbl;
        }
        for &(idx, _) in &changes {
            let x = idx % w;
            let y = idx / w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nidx = row + nx;
                    if !queued[nidx] && indices[nidx] != TRANSPARENT_INDEX && !stroke_mask[nidx] {
                        queued[nidx] = true;
                        next_active.push(nidx as u32);
                    }
                }
            }
        }
        for &nidx in &next_active {
            queued[nidx as usize] = false;
        }
        std::mem::swap(&mut active, &mut next_active);
        if active.is_empty() {
            break;
        }
    }
}

fn build_edge_lut(sigma_srgb: f32) -> [f32; EDGE_LUT_LEN] {
    let inv_2s2 = 1.0 / (2.0 * sigma_srgb * sigma_srgb).max(1e-6);
    let mut lut = [0.0f32; EDGE_LUT_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (-((i << EDGE_SHIFT) as f32) * inv_2s2).exp();
    }
    lut
}

#[inline]
fn is_boundary_8n(x: usize, y: usize, w: usize, h: usize, indices: &[u8], cur: u8) -> bool {
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            let nl = indices[row + nx];
            if nl != cur && nl != TRANSPARENT_INDEX {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn best_label_icm_srgb(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    buf: &WorkingBuffer,
    pal: &[[u8; 3]],
    indices: &[u8],
    beta: f32,
    edge_lut: &[f32; EDGE_LUT_LEN],
) -> u8 {
    let idx = y * w + x;
    let cur_label = indices[idx];
    let center = buf.srgb[idx];

    let mut candidates = [cur_label; 9];
    let mut cand_len = 1usize;
    let mut nb_labels = [TRANSPARENT_INDEX; 8];
    let mut nb_weights = [0.0f32; 8];
    let mut nb_len = 0usize;

    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);

    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            if nx == x && ny == y {
                continue;
            }
            let nidx = row + nx;
            let nl = indices[nidx];
            if nl == TRANSPARENT_INDEX {
                continue;
            }
            let d2 = srgb_dist_sq(center, buf.srgb[nidx]);
            let bucket = (d2 >> EDGE_SHIFT) as usize;
            let edge_term = if bucket < EDGE_LUT_LEN {
                edge_lut[bucket]
            } else {
                0.0
            };
            let spatial_w = if nx == x || ny == y { 1.0f32 } else { 0.707f32 };
            nb_labels[nb_len] = nl;
            nb_weights[nb_len] = spatial_w * edge_term;
            nb_len += 1;

            if !candidates[..cand_len].contains(&nl) && cand_len < candidates.len() {
                candidates[cand_len] = nl;
                cand_len += 1;
            }
        }
    }

    if cand_len == 1 {
        return cur_label;
    }

    const INV_MAX_DIST_SQ: f32 = 1.0 / (255.0 * 255.0 * 3.0);
    let mut best_label = cur_label;
    let mut best_energy = f32::INFINITY;
    for &cand in &candidates[..cand_len] {
        let data_cost = srgb_dist_sq(center, pal[cand as usize]) as f32 * INV_MAX_DIST_SQ;
        let mut smooth_cost = 0.0f32;
        for j in 0..nb_len {
            if nb_labels[j] != cand {
                smooth_cost += nb_weights[j];
            }
        }
        let energy = data_cost + beta * smooth_cost;
        if energy < best_energy {
            best_energy = energy;
            best_label = cand;
        }
    }
    best_label
}
