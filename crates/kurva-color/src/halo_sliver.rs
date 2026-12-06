//! Fragmented near-duplicate JPEG shade pruning and downstream collinear sliver reassignment.

use crate::alpha::TRANSPARENT_INDEX;
use crate::halo::{find_collinear_parents, has_boundary_halo_support};
use crate::palette::PaletteModel;
use crate::unmix_math::{linear_rgb, norm_srgb};

/// Maximum fraction of opaque pixels a fragmented near-duplicate JPEG shade may occupy.
const MAX_NOISE_SHADE_FRACTION: f32 = 0.15;

/// Maximum squared Oklab distance (`dE <= ~0.045`) for merging fragmented JPEG shades.
const NEAR_DUPLICATE_NOISE_SQ: f32 = 0.0020;

/// Merges fragmented near-duplicate palette shades caused by JPEG compression noise
/// (e.g. off-white blotches lacking a solid 3x3 core) into their closest major parent
/// color, while preserving genuine solid cel-shaded regions and >=3px rims.
pub fn prune_fragmented_near_duplicates(
    palette: &mut PaletteModel,
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    indices: &mut [u8],
    width: usize,
    height: usize,
    jpeg_noise_score: f32,
) -> bool {
    let n = palette.rgb.len();
    if jpeg_noise_score < 0.00055 || n < 3 || width < 3 || height < 3 {
        return false;
    }

    let (counts, solid_cores, opaque_total) = collect_core_stats(indices, width, height, n);
    if opaque_total == 0 {
        return false;
    }
    let max_pixels = ((opaque_total as f32) * MAX_NOISE_SHADE_FRACTION).ceil() as usize;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| counts[i]);

    let mut keep = vec![true; n];
    for &h in &order {
        if counts[h] == 0 || counts[h] > max_pixels || solid_cores[h] * 10 > counts[h] * 3 {
            continue;
        }
        let has_major_twin = (0..n).any(|p| {
            p != h
                && keep[p]
                && counts[p] >= counts[h] * 2
                && crate::region::dist_sq_oklab(palette.lab[h], palette.lab[p])
                    <= NEAR_DUPLICATE_NOISE_SQ
        });
        if has_major_twin {
            keep[h] = false;
        }
    }

    if keep.iter().all(|&k| k) {
        return false;
    }
    let _ = (lab, rgb_bytes);
    apply_nearest_keep_remap(palette, indices, &keep);
    true
}

fn collect_core_stats(
    indices: &[u8],
    width: usize,
    height: usize,
    n: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut counts = vec![0_usize; n];
    let mut solid_cores = vec![0_usize; n];
    let mut opaque_total = 0_usize;

    for y in 0..height {
        let row = y * width;
        let interior_y = y >= 1 && y + 1 < height;
        for x in 0..width {
            let label = indices[row + x];
            if label == TRANSPARENT_INDEX || usize::from(label) >= n {
                continue;
            }
            let u = usize::from(label);
            counts[u] += 1;
            opaque_total += 1;
            if interior_y && x >= 1 && x + 1 < width && is_solid_3x3(indices, width, x, y, label) {
                solid_cores[u] += 1;
            }
        }
    }
    (counts, solid_cores, opaque_total)
}

#[inline]
fn is_solid_3x3(indices: &[u8], width: usize, x: usize, y: usize, label: u8) -> bool {
    for ny in (y - 1)..=(y + 1) {
        let nrow = ny * width;
        for nx in (x - 1)..=(x + 1) {
            if indices[nrow + nx] != label {
                return false;
            }
        }
    }
    true
}

fn apply_nearest_keep_remap(palette: &mut PaletteModel, indices: &mut [u8], keep: &[bool]) {
    let n = palette.rgb.len();
    let mut new_lab = Vec::with_capacity(n);
    let mut new_rgb = Vec::with_capacity(n);
    let mut remap = [u8::MAX; 256];
    for i in 0..n {
        if keep[i] {
            remap[i] = new_rgb.len() as u8;
            new_lab.push(palette.lab[i]);
            new_rgb.push(palette.rgb[i]);
        }
    }
    if new_rgb.is_empty() {
        return;
    }

    for i in 0..n {
        if !keep[i] {
            let best_p = (0..n)
                .filter(|&p| keep[p])
                .min_by(|&a, &b| {
                    crate::region::dist_sq_oklab(palette.lab[i], palette.lab[a]).total_cmp(
                        &crate::region::dist_sq_oklab(palette.lab[i], palette.lab[b]),
                    )
                })
                .unwrap_or(0);
            remap[i] = remap[best_p];
        }
    }

    palette.lab = new_lab;
    palette.rgb = new_rgb;
    for slot in indices.iter_mut() {
        let cur = *slot;
        if cur != TRANSPARENT_INDEX {
            if let Some(&mapped) = remap.get(usize::from(cur)) {
                if mapped != u8::MAX {
                    *slot = mapped;
                }
            }
        }
    }
}

/// Evaluates downstream `flagged_sliver_colors` from `FitQualityReport` against the raster.
///
/// Drops only minor colors (`<= 3%` of opaque pixels) that form collinear boundary fringes
/// without a solid interior core, locally reassigning those pixels in linear RGB space.
/// Returns the sorted list of color IDs that were dropped.
pub fn reassign_halo_slivers(
    raster: &mut kurva_types::IndexedRaster,
    rgba_bytes: &[u8],
    candidates: &[u8],
) -> Vec<u8> {
    let n = raster.palette.len();
    let total = raster.indices.len();
    if n < 3
        || candidates.is_empty()
        || raster.width < 3
        || raster.height < 3
        || rgba_bytes.len() != total.saturating_mul(4)
    {
        return Vec::new();
    }

    let mut counts = vec![0_usize; n];
    let mut opaque_total = 0_usize;
    for &idx in &raster.indices {
        if idx != TRANSPARENT_INDEX && usize::from(idx) < n {
            counts[usize::from(idx)] += 1;
            opaque_total += 1;
        }
    }
    if opaque_total == 0 {
        return Vec::new();
    }

    let max_sliver_pixels = ((opaque_total as f32) * 0.03).ceil() as usize;
    let pal_lin: Vec<[f32; 3]> = raster.palette.iter().copied().map(linear_rgb).collect();
    let pal_srgb: Vec<[f32; 3]> = raster.palette.iter().copied().map(norm_srgb).collect();
    let mut keep = vec![true; n];
    let mut dropped = Vec::new();

    for &cand in candidates {
        let h = usize::from(cand);
        if h >= n || !keep[h] || counts[h] == 0 || counts[h] > max_sliver_pixels {
            continue;
        }
        let pairs = find_collinear_parents(h, &counts, &keep, &pal_lin, &pal_srgb);
        if !pairs.is_empty()
            && has_boundary_halo_support(cand, &pairs, &raster.indices, raster.width, raster.height)
        {
            keep[h] = false;
            dropped.push(cand);
        }
    }
    if dropped.is_empty() {
        return dropped;
    }

    reproject_dropped_sliver_pixels(raster, rgba_bytes, &pal_lin, &keep, &counts);
    dropped.sort_unstable();
    dropped
}

fn reproject_dropped_sliver_pixels(
    raster: &mut kurva_types::IndexedRaster,
    rgba_bytes: &[u8],
    pal_lin: &[[f32; 3]],
    keep: &[bool],
    counts: &[usize],
) {
    let (n, w, h) = (raster.palette.len(), raster.width, raster.height);
    let snapshot = raster.indices.clone();
    for (idx, slot) in raster.indices.iter_mut().enumerate() {
        let cur = *slot;
        if cur == TRANSPARENT_INDEX || keep.get(usize::from(cur)).copied().unwrap_or(true) {
            continue;
        }
        let (x, y) = (idx % w, idx / w);
        let base = idx * 4;
        let px_lin = linear_rgb(kurva_types::ColorRgb::new(
            rgba_bytes[base],
            rgba_bytes[base + 1],
            rgba_bytes[base + 2],
        ));
        let mut best_label: Option<(u8, f32)> = None;
        for ny in y.saturating_sub(2)..=(y + 2).min(h - 1) {
            for nx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                let nl = snapshot[ny * w + nx];
                let nu = usize::from(nl);
                if nl == TRANSPARENT_INDEX || nu >= n || !keep[nu] {
                    continue;
                }
                let d2 = (px_lin[0] - pal_lin[nu][0]).powi(2)
                    + (px_lin[1] - pal_lin[nu][1]).powi(2)
                    + (px_lin[2] - pal_lin[nu][2]).powi(2);
                if best_label.is_none_or(|(_, b_d2)| d2 < b_d2) {
                    best_label = Some((nl, d2));
                }
            }
        }
        if let Some((nl, _)) = best_label {
            *slot = nl;
        } else if let Some((fallback, _)) = (0..n)
            .filter(|&k| keep[k])
            .map(|k| (k as u8, counts[k]))
            .max_by_key(|&(_, c)| c)
        {
            *slot = fallback;
        }
    }
}
