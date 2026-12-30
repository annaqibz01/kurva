//! Weighted Oklab K-Means refinement, rare-accent preservation, and perceptual palette merging.

use kurva_types::{ColorRgb, Oklab, MAX_OPAQUE_PALETTE, TRANSPARENT_INDEX};

use crate::colorspace::{oklab_to_srgb, WorkingBuffer};
use crate::config::ResolvedParams;
use crate::palette_prune::{prune_collinear_non_core_entries, prune_halo_entries};
use crate::plateau_seed::compute_core_weights;
use crate::quantize_wu::{compute_plateau_weights, seed_palette_wu};

/// Output of palette quantization and initial nearest-centroid labeling.
#[derive(Debug, Clone)]
pub struct QuantizedResult {
    /// Canonical opaque palette entries (length `<= 255`).
    pub palette_rgb: Vec<ColorRgb>,
    /// Oklab coordinates matching `palette_rgb`.
    pub palette_lab: Vec<Oklab>,
    /// Row-major pixel indices (`TRANSPARENT_INDEX` for `alpha == 0`).
    pub indices: Vec<u8>,
}

/// Seed and refine the palette strictly from pure plateau cores (`core_mask`),
/// preventing JPEG ringing and anti-aliased edge pixels from contaminating palette colors.
pub fn quantize_from_cores(
    buf: &WorkingBuffer,
    core_mask: &[bool],
    params: &ResolvedParams,
) -> QuantizedResult {
    let weights = compute_core_weights(buf, core_mask);
    quantize_with_weights(buf, &weights, Some(core_mask), params)
}

/// Run plateau-weighted Wu seeding, Oklab K-Means refinement, rare-accent promotion, and merging.
pub fn quantize_buffer(buf: &WorkingBuffer, params: &ResolvedParams) -> QuantizedResult {
    let weights = compute_plateau_weights(buf);
    quantize_with_weights(buf, &weights, None, params)
}

fn quantize_with_weights(
    buf: &WorkingBuffer,
    weights: &[f32],
    core_mask: Option<&[bool]>,
    params: &ResolvedParams,
) -> QuantizedResult {
    let mut palette_lab = seed_palette_wu(buf, weights, params.max_colors);
    if palette_lab.is_empty() {
        return QuantizedResult {
            palette_rgb: Vec::new(),
            palette_lab: Vec::new(),
            indices: vec![TRANSPARENT_INDEX; buf.len()],
        };
    }

    refine_kmeans(buf, weights, &mut palette_lab, params.kmeans_max_iters);
    promote_rare_accents(buf, &mut palette_lab, params);
    merge_close_palette_entries(buf, &mut palette_lab, params.merge_delta_e);
    prune_halo_entries(buf, &mut palette_lab, params.merge_delta_e);
    if let Some(mask) = core_mask {
        prune_collinear_non_core_entries(buf, mask, &mut palette_lab, 0.035);
    }
    refine_kmeans(buf, weights, &mut palette_lab, 6);

    sort_palette_canonical(&mut palette_lab);
    let indices = assign_labels(buf, &palette_lab);
    let palette_rgb = palette_lab.iter().map(|&c| oklab_to_srgb(c)).collect();

    QuantizedResult {
        palette_rgb,
        palette_lab,
        indices,
    }
}

/// Bounded weighted K-Means refinement in Oklab (CWE-835 safe).
fn refine_kmeans(buf: &WorkingBuffer, weights: &[f32], palette: &mut [Oklab], max_iters: usize) {
    let k = palette.len();
    if k <= 1 {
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

        for i in 0..buf.len() {
            let w = weights[i] as f64;
            if w <= 0.0 || buf.alpha[i] == 0 {
                continue;
            }
            let lab = buf.pixel_oklab(i);
            let best = nearest_index(lab, palette);
            sum_l[best] += lab.l as f64 * w;
            sum_a[best] += lab.a as f64 * w;
            sum_b[best] += lab.b as f64 * w;
            sum_w[best] += w;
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
            max_shift_sq = max_shift_sq.max(palette[j].dist_sq(next));
            palette[j] = next;
        }

        if max_shift_sq < 1e-7 {
            break;
        }
    }
}

/// Preserve small, high-contrast accent colors (e.g., red dot or thin text) if capacity permits.
fn promote_rare_accents(buf: &WorkingBuffer, palette: &mut Vec<Oklab>, params: &ResolvedParams) {
    let thresh_sq = params.rare_accent_de * params.rare_accent_de;
    for _ in 0..4usize {
        if palette.len() >= params.max_colors.min(MAX_OPAQUE_PALETTE) {
            break;
        }
        let mut worst_err = 0.0f32;
        let mut worst_color: Option<Oklab> = None;

        for i in 0..buf.len() {
            if buf.alpha[i] < 220 {
                continue;
            }
            let lab = buf.pixel_oklab(i);
            if !lab.is_finite() {
                continue;
            }
            let best = nearest_index(lab, palette);
            let err = lab.dist_sq(palette[best]);
            if err > thresh_sq && err > worst_err {
                worst_err = err;
                worst_color = Some(lab);
            }
        }

        let Some(candidate) = worst_color else {
            break;
        };
        let support = (0..buf.len())
            .filter(|&i| buf.alpha[i] >= 220 && buf.pixel_oklab(i).dist_sq(candidate) < 0.0016)
            .count();
        if support >= 3 {
            palette.push(candidate);
        } else {
            break;
        }
    }
}

/// Merge closest palette pairs below `merge_delta_e`, weighted by pixel population.
fn merge_close_palette_entries(buf: &WorkingBuffer, palette: &mut Vec<Oklab>, merge_de: f32) {
    if palette.len() <= 1 || merge_de <= 0.0 {
        return;
    }

    let thresh_sq = merge_de * merge_de;
    let mut counts = vec![0u64; palette.len()];
    for i in 0..buf.len() {
        if buf.alpha[i] == 0 {
            continue;
        }
        counts[nearest_index(buf.pixel_oklab(i), palette)] += 1;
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

    while palette.len() > 1 {
        let mut best_pair = None;
        let mut best_d = thresh_sq;
        for i in 0..palette.len() {
            let li = crate::colorspace::oklab_to_linear(palette[i]);
            for j in (i + 1)..palette.len() {
                let d = palette[i].dist_sq(palette[j]);
                let lj = crate::colorspace::oklab_to_linear(palette[j]);
                let ld =
                    (li[0] - lj[0]).powi(2) + (li[1] - lj[1]).powi(2) + (li[2] - lj[2]).powi(2);
                if d < best_d || ld < 0.015 * 0.015 {
                    best_d = d.min(best_d);
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else {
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

/// Assign every opaque pixel to its closest Oklab palette entry.
pub fn assign_labels(buf: &WorkingBuffer, palette: &[Oklab]) -> Vec<u8> {
    let mut indices = vec![TRANSPARENT_INDEX; buf.len()];
    if palette.is_empty() {
        return indices;
    }
    for i in 0..buf.len() {
        indices[i] = if buf.alpha[i] == 0 {
            TRANSPARENT_INDEX
        } else {
            nearest_index(buf.pixel_oklab(i), palette) as u8
        };
    }
    indices
}

/// Return the index of the nearest Oklab palette color with deterministic tie-breaking.
#[inline]
pub fn nearest_index(color: Oklab, palette: &[Oklab]) -> usize {
    let mut best_idx = 0usize;
    let mut best_d = f32::INFINITY;
    for (idx, &p) in palette.iter().enumerate() {
        let d = color.dist_sq(p);
        if d < best_d {
            best_d = d;
            best_idx = idx;
        }
    }
    best_idx
}

fn sort_palette_canonical(palette: &mut [Oklab]) {
    palette.sort_by(|a, b| {
        a.l.total_cmp(&b.l)
            .then_with(|| a.a.total_cmp(&b.a))
            .then_with(|| a.b.total_cmp(&b.b))
    });
}
