//! Edge-aware MRF/Potts ICM label relaxation in Oklab to remove JPEG speckle and halos.

use kurva_types::{Oklab, TRANSPARENT_INDEX};

use crate::colorspace::WorkingBuffer;
use crate::config::ResolvedParams;

/// Perform bounded Iterated Conditional Modes (ICM) sweeps over the label map.
///
/// Minimizes `||c_p - mu_l||^2 + beta * sum_{q in N8(p)} w_pq * [l_q != l]`
/// where `w_pq` decays across strong perceptual edges so sharp corners stay crisp.
pub fn relax_labels_mrf(
    buf: &WorkingBuffer,
    palette: &[Oklab],
    indices: &mut [u8],
    stroke_mask: &[bool],
    params: &ResolvedParams,
) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 || palette.len() <= 1 || params.mrf_beta <= 0.0 {
        return;
    }

    let inv_2sig2 = 1.0 / (2.0 * params.mrf_edge_sigma * params.mrf_edge_sigma);
    let mut next = indices.to_vec();

    for _ in 0..params.mrf_max_iters {
        let mut changed = 0usize;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let cur = indices[idx];
                if cur == TRANSPARENT_INDEX || stroke_mask[idx] {
                    next[idx] = cur;
                    continue;
                }
                let best = best_label_icm(
                    x,
                    y,
                    w,
                    h,
                    buf,
                    palette,
                    indices,
                    params.mrf_beta,
                    inv_2sig2,
                );
                next[idx] = best;
                if best != cur {
                    changed += 1;
                }
            }
        }
        indices.copy_from_slice(&next);
        if changed == 0 {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn best_label_icm(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    buf: &WorkingBuffer,
    palette: &[Oklab],
    indices: &[u8],
    beta: f32,
    inv_2sig2: f32,
) -> u8 {
    let idx = y * w + x;
    let cur_label = indices[idx];
    let center = buf.pixel_oklab(idx);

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
            let d2 = center.dist_sq(buf.pixel_oklab(nidx));
            let spatial_w = if nx == x || ny == y { 1.0f32 } else { 0.707f32 };
            let edge_w = spatial_w * (-d2 * inv_2sig2).exp();
            nb_labels[nb_len] = nl;
            nb_weights[nb_len] = edge_w;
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

    let mut best_label = cur_label;
    let mut best_energy = f32::INFINITY;
    for &cand in &candidates[..cand_len] {
        let data_e = center.dist_sq(palette[cand as usize]);
        let mut smooth_e = 0.0f32;
        for i in 0..nb_len {
            if nb_labels[i] != cand {
                smooth_e += nb_weights[i];
            }
        }
        let total = data_e + beta * smooth_e;
        if total < best_energy - 1e-9 || (total <= best_energy + 1e-9 && cand < best_label) {
            best_energy = total;
            best_label = cand;
        }
    }

    best_label
}
