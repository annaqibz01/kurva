//! Histogram-bin Oklab K-Means refinement, rare-accent promotion, and perceptual merging.

use kurva_types::{Oklab, MAX_OPAQUE_PALETTE};

use crate::colorspace::{oklab_to_linear, oklab_to_srgb, srgb_dist_sq};
use crate::config::ResolvedParams;
use crate::histogram_srgb::WeightedOklabBin;
use crate::quantize_kmeans::nearest_index;

/// Bounded weighted K-Means refinement directly over surviving histogram bins (CWE-835 safe).
pub fn refine_kmeans_bins(bins: &[WeightedOklabBin], palette: &mut [Oklab], max_iters: usize) {
    let k = palette.len();
    if k <= 1 || bins.is_empty() {
        return;
    }

    let mut sum_l = vec![0.0f64; k];
    let mut sum_a = vec![0.0f64; k];
    let mut sum_b = vec![0.0f64; k];
    let mut sum_w = vec![0.0f64; k];

    for _ in 0..max_iters {
        sum_l.fill(0.0);
        sum_a.fill(0.0);
        sum_b.fill(0.0);
        sum_w.fill(0.0);

        for b in bins {
            let best = nearest_index(b.lab, palette);
            sum_l[best] += b.lab.l as f64 * b.weight;
            sum_a[best] += b.lab.a as f64 * b.weight;
            sum_b[best] += b.lab.b as f64 * b.weight;
            sum_w[best] += b.weight;
        }

        let mut max_shift_sq = 0.0f32;
        for j in 0..k {
            if sum_w[j] <= 1e-9 {
                continue;
            }
            let next = Oklab::new(
                (sum_l[j] / sum_w[j]) as f32,
                (sum_a[j] / sum_w[j]) as f32,
                (sum_b[j] / sum_w[j]) as f32,
            );
            if next.is_finite() {
                max_shift_sq = max_shift_sq.max(palette[j].dist_sq(next));
                palette[j] = next;
            }
        }

        if max_shift_sq < 1e-7 {
            break;
        }
    }
}

/// Promote rare, perceptually distant accents directly from histogram bins.
///
/// Includes a **dual-space shadow guard**: rejects promoting dark noise (e.g. `sRGB(17,17,17)`
/// near `(0,0,0)`) whose Oklab `L` is stretched by `cbrt` when its sRGB and linear distances
/// fall within the shadow noise envelope.
pub fn promote_rare_accents_bins(
    bins: &[WeightedOklabBin],
    palette: &mut Vec<Oklab>,
    noise_floor_srgb: f32,
    params: &ResolvedParams,
) {
    let thresh_sq = params.rare_accent_de * params.rare_accent_de;
    let shadow_srgb_cap = noise_floor_srgb.max(12.0);
    let shadow_srgb_sq = (shadow_srgb_cap * shadow_srgb_cap) as u32;
    let shadow_lin_sq = 0.020f32 * 0.020f32;

    for _ in 0..4usize {
        if palette.len() >= params.max_colors.min(MAX_OPAQUE_PALETTE) {
            break;
        }
        let pal_srgb: Vec<[u8; 3]> = palette
            .iter()
            .map(|&c| {
                let rgb = oklab_to_srgb(c);
                [rgb.r, rgb.g, rgb.b]
            })
            .collect();
        let pal_lin: Vec<[f32; 3]> = palette.iter().map(|&c| oklab_to_linear(c)).collect();

        let mut worst_err = 0.0f32;
        let mut worst_color: Option<Oklab> = None;

        for b in bins {
            if !b.lab.is_finite() {
                continue;
            }
            let best = nearest_index(b.lab, palette);
            let err = b.lab.dist_sq(palette[best]);
            if err <= thresh_sq || err <= worst_err {
                continue;
            }
            // Dual-space shadow guard: ignore near-black/shadow JPEG lifting.
            let ds2 = srgb_dist_sq(b.srgb, pal_srgb[best]);
            let pl = pal_lin[best];
            let dl2 = (b.linear[0] - pl[0]).powi(2)
                + (b.linear[1] - pl[1]).powi(2)
                + (b.linear[2] - pl[2]).powi(2);
            if ds2 <= shadow_srgb_sq && dl2 <= shadow_lin_sq {
                continue;
            }
            worst_err = err;
            worst_color = Some(b.lab);
        }

        let Some(candidate) = worst_color else {
            break;
        };
        let support: u64 = bins
            .iter()
            .filter(|b| b.lab.dist_sq(candidate) < 0.0016)
            .map(|b| b.count)
            .sum();
        if support >= 3 {
            palette.push(candidate);
        } else {
            break;
        }
    }
}

/// Merge closest palette pairs below `merge_delta_e` (and optionally near-black linear
/// distance `< 0.015`) using histogram bin counts as population weights.
pub fn merge_close_palette_entries_bins(
    bins: &[WeightedOklabBin],
    palette: &mut Vec<Oklab>,
    merge_de: f32,
    merge_near_black: bool,
) {
    if palette.len() <= 1 || merge_de <= 0.0 {
        return;
    }

    let thresh_sq = merge_de * merge_de;
    let mut counts = vec![0u64; palette.len()];
    for b in bins {
        counts[nearest_index(b.lab, palette)] += b.count;
    }

    let mut keep_p = Vec::with_capacity(palette.len());
    let mut keep_c = Vec::with_capacity(palette.len());
    for (idx, &c) in counts.iter().enumerate() {
        if c > 0 {
            keep_p.push(palette[idx]);
            keep_c.push(c);
        }
    }
    *palette = keep_p;
    counts = keep_c;

    let near_black_sq = 0.015f32 * 0.015f32;
    while palette.len() > 1 {
        let Some((i, j)) = find_closest_pair(palette, thresh_sq, merge_near_black, near_black_sq)
        else {
            break;
        };
        let ci = counts[i] as f64;
        let cj = counts[j] as f64;
        let tot = (ci + cj).max(1.0);
        palette[i] = Oklab::new(
            ((palette[i].l as f64 * ci + palette[j].l as f64 * cj) / tot) as f32,
            ((palette[i].a as f64 * ci + palette[j].a as f64 * cj) / tot) as f32,
            ((palette[i].b as f64 * ci + palette[j].b as f64 * cj) / tot) as f32,
        );
        counts[i] += counts[j];
        palette.remove(j);
        counts.remove(j);
    }
}

fn find_closest_pair(
    palette: &[Oklab],
    thresh_sq: f32,
    merge_near_black: bool,
    near_black_sq: f32,
) -> Option<(usize, usize)> {
    let mut best_pair = None;
    let mut best_d = thresh_sq;
    for i in 0..palette.len() {
        let li = if merge_near_black {
            oklab_to_linear(palette[i])
        } else {
            [0.0; 3]
        };
        for j in (i + 1)..palette.len() {
            let d = palette[i].dist_sq(palette[j]);
            let near_black = if merge_near_black {
                let lj = oklab_to_linear(palette[j]);
                let ld =
                    (li[0] - lj[0]).powi(2) + (li[1] - lj[1]).powi(2) + (li[2] - lj[2]).powi(2);
                ld < near_black_sq
            } else {
                false
            };
            if d < best_d || near_black {
                best_d = d.min(best_d);
                best_pair = Some((i, j));
            }
        }
    }
    best_pair
}
