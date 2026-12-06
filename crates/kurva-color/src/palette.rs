//! Pure-region palette clustering in Oklab space.

use kurva_types::ColorRgb;

use crate::alpha::{AlphaMap, AlphaState};
use crate::oklab;
use crate::palette_auto::{estimate_natural_k, AUTO_K_CEILING};
use crate::region::{dist_sq_oklab, PureRegion};

/// Final quantized palette in both Oklab and sRGB representations.
pub struct PaletteModel {
    pub lab: Vec<[f32; 3]>,
    pub rgb: Vec<ColorRgb>,
}

/// Squared Oklab distance below which near-duplicate palette entries are iteratively merged.
pub(crate) const MIN_PALETTE_DELTA_E_SQ: f32 = 0.0022;

/// Number of weighted Lloyd refinement iterations.
const LLOYD_ITERS: usize = 8;

/// Clusters pure `FlatInterior` region centroids into at most `max_colors` palette entries.
#[allow(dead_code)]
pub fn build(regions: &[PureRegion], fallback_lab: &[[f32; 3]], max_colors: usize) -> PaletteModel {
    build_with_options(regions, fallback_lab, None, max_colors, false)
}

/// Clusters pure regions with optional Auto-K natural palette discovery and alpha safety.
pub fn build_with_options(
    regions: &[PureRegion],
    fallback_lab: &[[f32; 3]],
    alpha: Option<&AlphaMap>,
    max_colors: usize,
    auto_colors: bool,
) -> PaletteModel {
    let cap = match alpha {
        Some(a) if a.has_transparency => max_colors.clamp(1, 255),
        _ => max_colors.max(1),
    };

    if regions.is_empty() {
        return fallback_palette(fallback_lab, alpha, cap);
    }

    let seed_regions: Vec<PureRegion> = {
        let clean: Vec<PureRegion> = regions
            .iter()
            .filter(|r| r.has_stroke || r.pixel_count >= 2 || r.purity >= 0.75)
            .cloned()
            .collect();
        if clean.is_empty() {
            regions.to_vec()
        } else {
            clean
        }
    };

    let target_k = if auto_colors {
        estimate_natural_k(&seed_regions, cap.min(AUTO_K_CEILING))
    } else {
        cap.min(seed_regions.len()).max(1)
    };

    let mut centroids = furthest_point_init(&seed_regions, target_k);
    weighted_lloyd(&seed_regions, &mut centroids);
    let pruned = deduplicate_centroids(&seed_regions, &centroids);

    let rgb = pruned.iter().copied().map(oklab::to_srgb).collect();
    PaletteModel { lab: pruned, rgb }
}

fn fallback_palette(
    fallback_lab: &[[f32; 3]],
    alpha: Option<&AlphaMap>,
    cap: usize,
) -> PaletteModel {
    let mut lab_entries = Vec::new();
    for (idx, &c) in fallback_lab.iter().enumerate() {
        if let Some(a) = alpha {
            if a.states.get(idx).copied() == Some(AlphaState::Transparent) {
                continue;
            }
        }
        if !lab_entries
            .iter()
            .any(|&e| dist_sq_oklab(e, c) <= MIN_PALETTE_DELTA_E_SQ)
        {
            lab_entries.push(c);
            if lab_entries.len() == cap {
                break;
            }
        }
    }
    if lab_entries.is_empty() {
        lab_entries.push([0.0, 0.0, 0.0]);
    }
    let rgb = lab_entries.iter().copied().map(oklab::to_srgb).collect();
    PaletteModel {
        lab: lab_entries,
        rgb,
    }
}

/// Deterministic weighted furthest-point initialization.
pub(crate) fn furthest_point_init(regions: &[PureRegion], k: usize) -> Vec<[f32; 3]> {
    let mut centroids = Vec::with_capacity(k);
    let first_idx = regions
        .iter()
        .enumerate()
        .max_by_key(|&(_, r)| r.pixel_count)
        .map_or(0, |(idx, _)| idx);
    centroids.push(regions[first_idx].mean_lab);

    let mut min_dists: Vec<f32> = regions
        .iter()
        .map(|r| dist_sq_oklab(r.mean_lab, centroids[0]))
        .collect();

    while centroids.len() < k {
        let mut best_idx = 0;
        let mut best_dist = -1.0_f32;
        for (i, &d) in min_dists.iter().enumerate() {
            let area_weight = (regions[i].pixel_count as f32).sqrt().min(24.0);
            let weighted = d * regions[i].purity * area_weight;
            if weighted > best_dist {
                best_dist = weighted;
                best_idx = i;
            }
        }
        if best_dist <= 1e-8 {
            break;
        }
        let next_c = regions[best_idx].mean_lab;
        centroids.push(next_c);
        for (i, r) in regions.iter().enumerate() {
            let d = dist_sq_oklab(r.mean_lab, next_c);
            if d < min_dists[i] {
                min_dists[i] = d;
            }
        }
    }
    centroids
}

fn weighted_lloyd(regions: &[PureRegion], centroids: &mut [[f32; 3]]) {
    let k = centroids.len();
    let mut sums = vec![[0.0_f64; 3]; k];
    let mut weights = vec![0.0_f64; k];

    for _ in 0..LLOYD_ITERS {
        sums.fill([0.0; 3]);
        weights.fill(0.0);

        for r in regions {
            let best = nearest_centroid(r.mean_lab, centroids);
            let w = r.pixel_count as f64 * f64::from(r.purity);
            sums[best][0] += f64::from(r.mean_lab[0]) * w;
            sums[best][1] += f64::from(r.mean_lab[1]) * w;
            sums[best][2] += f64::from(r.mean_lab[2]) * w;
            weights[best] += w;
        }

        for i in 0..k {
            if weights[i] > 0.0 {
                let inv = 1.0 / weights[i];
                centroids[i] = [
                    (sums[i][0] * inv) as f32,
                    (sums[i][1] * inv) as f32,
                    (sums[i][2] * inv) as f32,
                ];
            }
        }
    }
}

pub(crate) fn is_perceptual_duplicate(a: [f32; 3], b: [f32; 3]) -> bool {
    if dist_sq_oklab(a, b) < MIN_PALETTE_DELTA_E_SQ {
        return true;
    }
    if a[0].min(b[0]) < 0.30 {
        let ca = oklab::to_srgb(a);
        let cb = oklab::to_srgb(b);
        return ca.r.abs_diff(cb.r) <= 10 && ca.g.abs_diff(cb.g) <= 10 && ca.b.abs_diff(cb.b) <= 10;
    }
    false
}

fn deduplicate_centroids(regions: &[PureRegion], centroids: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut counts = vec![0_usize; centroids.len()];
    for r in regions {
        let best = nearest_centroid(r.mean_lab, centroids);
        counts[best] += r.pixel_count;
    }

    let mut entries: Vec<([f32; 3], usize)> = centroids
        .iter()
        .copied()
        .zip(counts)
        .filter(|&(_, count)| count > 0)
        .collect();

    while entries.len() > 1 {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_dist = f32::INFINITY;
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                if !is_perceptual_duplicate(entries[i].0, entries[j].0) {
                    continue;
                }
                let d = dist_sq_oklab(entries[i].0, entries[j].0);
                if d < best_dist {
                    best_dist = d;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else {
            break;
        };
        let (ci, wi_u) = entries[i];
        let (cj, wj_u) = entries[j];
        let wi = wi_u as f32;
        let wj = wj_u as f32;
        let inv = 1.0 / (wi + wj);
        entries[i] = (
            [
                (ci[0] * wi + cj[0] * wj) * inv,
                (ci[1] * wi + cj[1] * wj) * inv,
                (ci[2] * wi + cj[2] * wj) * inv,
            ],
            wi_u + wj_u,
        );
        entries.swap_remove(j);
    }

    entries.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0[0].total_cmp(&b.0[0]))
            .then_with(|| a.0[1].total_cmp(&b.0[1]))
            .then_with(|| a.0[2].total_cmp(&b.0[2]))
    });

    if entries.is_empty() && !centroids.is_empty() {
        return vec![centroids[0]];
    }
    entries.into_iter().map(|(c, _)| c).collect()
}

#[inline]
pub(crate) fn nearest_centroid(color: [f32; 3], centroids: &[[f32; 3]]) -> usize {
    let mut best_idx = 0;
    let mut best_dist = f32::INFINITY;
    for (i, &c) in centroids.iter().enumerate() {
        let d = dist_sq_oklab(color, c);
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    best_idx
}
