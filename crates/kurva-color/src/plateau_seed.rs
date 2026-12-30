//! Adaptive sRGB plateau-first core extraction with continuous noise-floor tolerance
//! and coherence rescue for small accents and thin strokes.

use std::collections::VecDeque;

use crate::colorspace::{srgb_dist_sq, WorkingBuffer};

/// Compute a continuous sRGB plateau flatness threshold from the measured `noise_floor_srgb`
/// and whether denoising ran.
#[inline]
pub fn compute_tau_flat_srgb(noise_floor_srgb: f32, denoise_applied: bool) -> u32 {
    let base = if denoise_applied { 10.0 } else { 4.5 };
    let adaptive = (noise_floor_srgb * 1.45 + base).clamp(4.0, 28.0);
    adaptive.round() as u32
}

/// Build a boolean mask marking pure flat interior pixels (`true`) suitable for palette seeding.
///
/// Uses integer sRGB Euclidean distance (`tau_flat_srgb`) instead of Oklab so dark JPEG noise
/// near `(0, 0, 0)` is not artificially stretched by `cbrt`.
pub fn build_plateau_mask(
    buf: &WorkingBuffer,
    stroke_mask: &[bool],
    tau_flat_srgb: u32,
) -> Vec<bool> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();
    if w < 3 || h < 3 || n == 0 {
        return buf.alpha.iter().map(|&a| a > 0).collect();
    }

    let tau_sq = tau_flat_srgb.saturating_mul(tau_flat_srgb);
    let mut flat = vec![false; n];
    let srgb = &buf.srgb;
    let alpha = &buf.alpha;
    for y in 1..(h - 1) {
        let row = y * w;
        let prev_rgb = &srgb[row - w..row];
        let curr_rgb = &srgb[row..row + w];
        let next_rgb = &srgb[row + w..row + 2 * w];
        let prev_a = &alpha[row - w..row];
        let curr_a = &alpha[row..row + w];
        let next_a = &alpha[row + w..row + 2 * w];
        let flat_row = &mut flat[row..row + w];
        for x in 1..(w - 1) {
            if curr_a[x] < 16 {
                continue;
            }
            if prev_a[x - 1] < 16
                || prev_a[x] < 16
                || prev_a[x + 1] < 16
                || curr_a[x - 1] < 16
                || curr_a[x + 1] < 16
                || next_a[x - 1] < 16
                || next_a[x] < 16
                || next_a[x + 1] < 16
            {
                continue;
            }
            let c = curr_rgb[x];
            if prev_rgb[x - 1] == c
                && prev_rgb[x] == c
                && prev_rgb[x + 1] == c
                && curr_rgb[x - 1] == c
                && curr_rgb[x + 1] == c
                && next_rgb[x - 1] == c
                && next_rgb[x] == c
                && next_rgb[x + 1] == c
            {
                flat_row[x] = true;
                continue;
            }
            if srgb_dist_sq(c, prev_rgb[x - 1]) <= tau_sq
                && srgb_dist_sq(c, prev_rgb[x]) <= tau_sq
                && srgb_dist_sq(c, prev_rgb[x + 1]) <= tau_sq
                && srgb_dist_sq(c, curr_rgb[x - 1]) <= tau_sq
                && srgb_dist_sq(c, curr_rgb[x + 1]) <= tau_sq
                && srgb_dist_sq(c, next_rgb[x - 1]) <= tau_sq
                && srgb_dist_sq(c, next_rgb[x]) <= tau_sq
                && srgb_dist_sq(c, next_rgb[x + 1]) <= tau_sq
            {
                flat_row[x] = true;
            }
        }
    }

    let mut core = erode_4n(&flat, w, h);
    let rescue_thresh = (tau_flat_srgb as f32 * 1.4).round() as u32;
    let rescued = rescue_coherent_accents(buf, &core, stroke_mask, rescue_thresh * rescue_thresh);
    for (i, r) in rescued.into_iter().enumerate() {
        if r {
            core[i] = true;
        }
    }

    let opaque_cnt = buf.alpha.iter().filter(|&&a| a > 0).count().max(1);
    let core_cnt = core.iter().filter(|&&c| c).count();
    if core_cnt * 100 < opaque_cnt {
        return flat_or_opaque(buf, &flat);
    }

    core
}

/// Compute palette-seeding weights assigning weight strictly to pure core pixels.
pub fn compute_core_weights(buf: &WorkingBuffer, core_mask: &[bool]) -> Vec<f32> {
    let mut weights = vec![0.0f32; buf.len()];
    for (i, &is_core) in core_mask.iter().enumerate() {
        if is_core && buf.alpha[i] > 0 {
            weights[i] = (buf.alpha[i] as f32 / 255.0).max(0.25);
        }
    }
    weights
}

fn erode_4n(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; mask.len()];
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let idx = row + x;
            if mask[idx] && mask[idx - 1] && mask[idx + 1] && mask[idx - w] && mask[idx + w] {
                out[idx] = true;
            }
        }
    }
    out
}

/// Rescue small coherent groups excluded by erosion (e.g., thin strokes, punctuation, accents).
fn rescue_coherent_accents(
    buf: &WorkingBuffer,
    core: &[bool],
    stroke_mask: &[bool],
    sim_thresh_sq: u32,
) -> Vec<bool> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut visited = vec![false; buf.len()];
    let mut rescue = vec![false; buf.len()];
    let mut queue = VecDeque::new();

    for start in 0..buf.len() {
        if visited[start] || core[start] || buf.alpha[start] < 200 || !stroke_mask[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let seed_color = buf.srgb[start];
        let mut group = Vec::new();

        while let Some(cur) = queue.pop_front() {
            group.push(cur);
            if group.len() > 256 {
                break;
            }
            let cx = cur % w;
            let cy = cur / w;
            let neighbors = [
                (cx > 0).then_some(cur.saturating_sub(1)),
                (cx + 1 < w).then_some(cur + 1),
                (cy > 0).then_some(cur.saturating_sub(w)),
                (cy + 1 < h).then_some(cur + w),
            ];
            for nb in neighbors.into_iter().flatten() {
                if visited[nb] || core[nb] || buf.alpha[nb] < 200 {
                    continue;
                }
                if srgb_dist_sq(seed_color, buf.srgb[nb]) <= sim_thresh_sq {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        if group.len() >= 3 {
            for p in group {
                rescue[p] = true;
            }
        }
    }

    rescue
}

fn flat_or_opaque(buf: &WorkingBuffer, flat: &[bool]) -> Vec<bool> {
    let flat_cnt = flat.iter().filter(|&&f| f).count();
    if flat_cnt >= 16 {
        flat.to_vec()
    } else {
        buf.alpha.iter().map(|&a| a > 0).collect()
    }
}
