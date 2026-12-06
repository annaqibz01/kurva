//! Spatial-collinear anti-aliasing halo detection and palette pruning.

use crate::alpha::TRANSPARENT_INDEX;
use crate::palette::PaletteModel;
use crate::unmix_math::{linear_rgb, norm_srgb};

/// Maximum fraction of opaque pixels a candidate color may occupy to be considered a halo.
const MAX_HALO_AREA_FRACTION: f32 = 0.04;

/// Maximum normalized perpendicular residual (`~18/255`) for collinear halo matching.
const HALO_RESIDUAL_TOL_SQ: f32 = (18.0 / 255.0) * (18.0 / 255.0);

/// Removes small palette entries whose pixels lie collinearly between larger palette
/// colors, remapping surviving labels and locally re-unmixing only pruned pixels.
///
/// Returns `true` if at least one halo entry was pruned from `palette`.
pub fn prune_collinear_halos(
    palette: &mut PaletteModel,
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    indices: &mut [u8],
    width: usize,
    height: usize,
) -> bool {
    let n = palette.rgb.len();
    if n < 3 || width < 3 || height < 3 {
        return false;
    }

    let mut counts = vec![0_usize; n];
    let mut opaque_total = 0_usize;
    for &idx in indices.iter() {
        if idx != TRANSPARENT_INDEX && usize::from(idx) < n {
            counts[usize::from(idx)] += 1;
            opaque_total += 1;
        }
    }
    if opaque_total == 0 {
        return false;
    }

    let pal_lin: Vec<[f32; 3]> = palette.rgb.iter().copied().map(linear_rgb).collect();
    let pal_srgb: Vec<[f32; 3]> = palette.rgb.iter().copied().map(norm_srgb).collect();
    let max_halo_pixels = ((opaque_total as f32) * MAX_HALO_AREA_FRACTION).ceil() as usize;

    let mut keep = vec![true; n];
    for h in 0..n {
        if counts[h] == 0 || counts[h] > max_halo_pixels {
            continue;
        }
        let pairs = find_collinear_parents(h, &counts, &keep, &pal_lin, &pal_srgb);
        if !pairs.is_empty() && has_boundary_halo_support(h as u8, &pairs, indices, width, height) {
            keep[h] = false;
        }
    }

    if keep.iter().all(|&k| k) {
        return false;
    }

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
        return false;
    }
    palette.lab = new_lab;
    palette.rgb = new_rgb;

    let new_lin: Vec<[f32; 3]> = palette.rgb.iter().copied().map(linear_rgb).collect();
    let new_srgb: Vec<[f32; 3]> = palette.rgb.iter().copied().map(norm_srgb).collect();

    let mut pruned_pixels = Vec::new();
    for (idx, slot) in indices.iter_mut().enumerate() {
        let cur = *slot;
        if cur == TRANSPARENT_INDEX {
            continue;
        }
        let mapped = remap.get(usize::from(cur)).copied().unwrap_or(u8::MAX);
        if mapped != u8::MAX {
            *slot = mapped;
        } else {
            *slot = u8::MAX;
            pruned_pixels.push(idx);
        }
    }

    let mut candidates = Vec::with_capacity(16);
    let mut commits: Vec<(usize, u8)> = Vec::with_capacity(pruned_pixels.len());
    for radius in [1_usize, 2_usize] {
        if pruned_pixels.is_empty() {
            break;
        }
        commits.clear();
        let mut next_pruned = Vec::new();
        for &idx in &pruned_pixels {
            let (x, y) = (idx % width, idx / width);
            candidates.clear();
            for ny in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
                for nx in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
                    let nl = indices[ny * width + nx];
                    if nl != TRANSPARENT_INDEX && nl != u8::MAX && !candidates.contains(&nl) {
                        candidates.push(nl);
                    }
                }
            }
            if candidates.len() >= 2 {
                let base = idx * 3;
                let px = kurva_types::ColorRgb::new(
                    rgb_bytes[base],
                    rgb_bytes[base + 1],
                    rgb_bytes[base + 2],
                );
                if let Some(snapped) = crate::unmix_math::unmix_dual_pair(
                    linear_rgb(px),
                    norm_srgb(px),
                    &candidates,
                    &new_lin,
                    &new_srgb,
                ) {
                    commits.push((idx, snapped));
                    continue;
                }
            }
            if candidates.len() == 1 && radius > 1 {
                commits.push((idx, candidates[0]));
            } else if radius == 2 && !candidates.is_empty() {
                commits.push((
                    idx,
                    crate::unmix_math::best_among_candidates(lab[idx], &candidates, &palette.lab),
                ));
            } else {
                next_pruned.push(idx);
            }
        }
        for &(idx, label) in &commits {
            indices[idx] = label;
        }
        pruned_pixels = next_pruned;
    }

    for idx in pruned_pixels {
        indices[idx] = crate::palette::nearest_centroid(lab[idx], &palette.lab) as u8;
    }
    true
}

fn find_collinear_parents(
    h: usize,
    counts: &[usize],
    keep: &[bool],
    pal_lin: &[[f32; 3]],
    pal_srgb: &[[f32; 3]],
) -> Vec<(u8, u8)> {
    let ch_lin = pal_lin[h];
    let ch_srgb = pal_srgb[h];
    let n = counts.len();
    let mut pairs = Vec::new();

    for a in 0..n {
        if a == h || !keep[a] || counts[a] <= counts[h] * 2 {
            continue;
        }
        for b in (a + 1)..n {
            if b == h || !keep[b] || counts[b] <= counts[h] * 2 {
                continue;
            }
            if is_on_segment(ch_lin, pal_lin[a], pal_lin[b])
                || is_on_segment(ch_srgb, pal_srgb[a], pal_srgb[b])
            {
                pairs.push((a as u8, b as u8));
            }
        }
    }
    pairs
}

fn is_on_segment(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> bool {
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if norm_sq < 1e-6 {
        return false;
    }
    let cb = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let alpha = (cb[0] * ab[0] + cb[1] * ab[1] + cb[2] * ab[2]) / norm_sq;
    if !(0.08..=0.92).contains(&alpha) {
        return false;
    }
    let res = [
        c[0] - (b[0] + alpha * ab[0]),
        c[1] - (b[1] + alpha * ab[1]),
        c[2] - (b[2] + alpha * ab[2]),
    ];
    let res_sq = res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
    res_sq <= HALO_RESIDUAL_TOL_SQ
}

/// Checks that `h` lacks a solid interior core and touches any valid parent pair nearby.
fn has_boundary_halo_support(
    h: u8,
    pairs: &[(u8, u8)],
    indices: &[u8],
    width: usize,
    height: usize,
) -> bool {
    let mut total_h = 0_usize;
    let mut border_to_parents = 0_usize;
    let mut solid_core = 0_usize;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if indices[idx] != h {
                continue;
            }
            total_h += 1;
            let mut seen = [false; 256];
            let mut all_same = true;
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(width - 1);
            let y0 = y.saturating_sub(2);
            let y1 = (y + 2).min(height - 1);

            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let nl = indices[ny * width + nx];
                    if nl != h {
                        all_same = false;
                        if nl != TRANSPARENT_INDEX {
                            seen[usize::from(nl)] = true;
                        }
                    }
                }
            }
            if pairs
                .iter()
                .any(|&(pa, pb)| seen[usize::from(pa)] && seen[usize::from(pb)])
            {
                border_to_parents += 1;
            }
            if all_same && x >= 2 && y >= 2 && x + 2 < width && y + 2 < height {
                solid_core += 1;
            }
        }
    }

    total_h > 0 && solid_core * 10 <= total_h && border_to_parents * 10 >= total_h * 6
}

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

    let mut counts = vec![0_usize; n];
    let mut solid_cores = vec![0_usize; n];
    let mut opaque_total = 0_usize;

    for y in 0..height {
        let row = y * width;
        let interior_y = y >= 1 && y + 1 < height;
        for x in 0..width {
            let idx = row + x;
            let label = indices[idx];
            if label == TRANSPARENT_INDEX || usize::from(label) >= n {
                continue;
            }
            let u = usize::from(label);
            counts[u] += 1;
            opaque_total += 1;

            if interior_y && x >= 1 && x + 1 < width {
                let mut all_same = true;
                'win: for ny in (y - 1)..=(y + 1) {
                    let nrow = ny * width;
                    for nx in (x - 1)..=(x + 1) {
                        if indices[nrow + nx] != label {
                            all_same = false;
                            break 'win;
                        }
                    }
                }
                if all_same {
                    solid_cores[u] += 1;
                }
            }
        }
    }

    if opaque_total == 0 {
        return false;
    }
    let max_pixels = ((opaque_total as f32) * MAX_NOISE_SHADE_FRACTION).ceil() as usize;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| counts[i]);

    let mut keep = vec![true; n];
    for &h in &order {
        if counts[h] == 0 || counts[h] > max_pixels {
            continue;
        }
        // Genuine solid cel-shaded regions and >=3px rims have a dense 3x3 core (> 30%).
        if solid_cores[h] * 10 > counts[h] * 3 {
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
        return false;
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
    let _ = (lab, rgb_bytes);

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
    true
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

    let w = raster.width;
    let h = raster.height;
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
    dropped.sort_unstable();
    dropped
}

#[cfg(test)]
mod tests {
    use super::reassign_halo_slivers;
    use kurva_types::{ColorRgb, IndexedRaster};

    #[test]
    fn reassigns_thin_collinear_halo_slivers_into_adjacent_parent_colors() {
        let w = 24_usize;
        let h = 12_usize;
        let palette = vec![
            ColorRgb::new(0, 0, 0),
            ColorRgb::new(255, 255, 255),
            ColorRgb::new(128, 128, 128),
        ];
        let mut indices = vec![0_u8; w * h];
        let mut rgba = vec![0_u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let base = idx * 4;
                if x < 11 {
                    indices[idx] = 0;
                    rgba[base..base + 4].copy_from_slice(&[0, 0, 0, 255]);
                } else if x == 11 && (2..10).contains(&y) {
                    indices[idx] = 2;
                    rgba[base..base + 4].copy_from_slice(&[220, 220, 220, 255]);
                } else {
                    indices[idx] = 1;
                    rgba[base..base + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mut raster = IndexedRaster::new(w, h, palette, indices).expect("valid raster");
        let dropped = reassign_halo_slivers(&mut raster, &rgba, &[2]);
        assert_eq!(dropped, vec![2]);
        assert!(!raster.indices.contains(&2));
    }

    #[test]
    fn prunes_halo_bridging_secondary_parent_pair() {
        use super::prune_collinear_halos;
        use crate::oklab::from_srgb;
        use crate::palette::PaletteModel;

        let w = 24_usize;
        let h = 16_usize;
        // Palette: 0=black, 1=white, 2=magenta, 3=green, 4=gray.
        // Gray sits between (0, 1) AND between (2, 3); pixels of gray only touch (2, 3).
        let rgb = vec![
            ColorRgb::new(0, 0, 0),
            ColorRgb::new(255, 255, 255),
            ColorRgb::new(255, 0, 255),
            ColorRgb::new(0, 255, 0),
            ColorRgb::new(128, 128, 128),
        ];
        let pal_lab: Vec<[f32; 3]> = rgb.iter().copied().map(from_srgb).collect();
        let mut palette = PaletteModel { lab: pal_lab, rgb };

        let mut indices = vec![0_u8; w * h];
        let mut rgb_bytes = vec![0_u8; w * h * 3];
        let mut lab = vec![[0.0_f32; 3]; w * h];

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let label = if y < 6 {
                    if x < 12 {
                        0
                    } else {
                        1
                    }
                } else if x == 12 && (8..14).contains(&y) {
                    4
                } else if x < 12 {
                    2
                } else {
                    3
                };
                indices[idx] = label;
                let pixel = match label {
                    // Make sliver pixel slightly closer to green so local re-unmix shifts deterministically.
                    4 => ColorRgb::new(100, 155, 100),
                    _ => palette.rgb[usize::from(label)],
                };
                rgb_bytes[idx * 3] = pixel.r;
                rgb_bytes[idx * 3 + 1] = pixel.g;
                rgb_bytes[idx * 3 + 2] = pixel.b;
                lab[idx] = from_srgb(pixel);
            }
        }

        let changed = prune_collinear_halos(&mut palette, &lab, &rgb_bytes, &mut indices, w, h);
        assert!(changed, "secondary parent pair halo must be pruned");
        assert_eq!(palette.rgb.len(), 4);
        assert!(indices.iter().all(|&i| i < 4));
    }

    #[test]
    fn fragmented_near_duplicate_jpeg_shade_pruned_while_solid_shading_preserved() {
        use super::prune_fragmented_near_duplicates;
        use crate::oklab::from_srgb;
        use crate::palette::PaletteModel;

        let (w, h) = (32_usize, 32_usize);
        // 0=white, 1=black, 2=near-white (#f5f5f5).
        let rgb = vec![
            ColorRgb::new(254, 254, 254),
            ColorRgb::new(30, 30, 30),
            ColorRgb::new(245, 245, 245),
        ];
        let pal_lab: Vec<[f32; 3]> = rgb.iter().copied().map(from_srgb).collect();

        // Case A: #ededee appears as scattered 2x2 blotches inside white -> pruned.
        let mut pal_a = PaletteModel {
            lab: pal_lab.clone(),
            rgb: rgb.clone(),
        };
        let mut idx_a = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if y >= 24 {
                    idx_a[y * w + x] = 1;
                } else if (x % 4 < 2) && (y % 4 < 2) && x < 20 && y < 16 {
                    idx_a[y * w + x] = 2;
                }
            }
        }
        let rgb_a: Vec<u8> = idx_a
            .iter()
            .flat_map(|&i| {
                let c = rgb[usize::from(i)];
                [c.r, c.g, c.b]
            })
            .collect();
        let lab_a: Vec<[f32; 3]> = rgb_a
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| from_srgb(ColorRgb::new(c[0], c[1], c[2])))
            .collect();
        assert!(prune_fragmented_near_duplicates(
            &mut pal_a, &lab_a, &rgb_a, &mut idx_a, w, h, 0.001
        ));
        assert_eq!(pal_a.rgb.len(), 2, "fragmented near-white must be pruned");

        // Case B: #ededee forms a solid 10x10 cel-shaded patch -> preserved!
        let mut pal_b = PaletteModel {
            lab: pal_lab,
            rgb: rgb.clone(),
        };
        let mut idx_b = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if y >= 24 {
                    idx_b[y * w + x] = 1;
                } else if (4..14).contains(&x) && (4..14).contains(&y) {
                    idx_b[y * w + x] = 2;
                }
            }
        }
        let rgb_b: Vec<u8> = idx_b
            .iter()
            .flat_map(|&i| {
                let c = rgb[usize::from(i)];
                [c.r, c.g, c.b]
            })
            .collect();
        let lab_b: Vec<[f32; 3]> = rgb_b
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| from_srgb(ColorRgb::new(c[0], c[1], c[2])))
            .collect();
        assert!(!prune_fragmented_near_duplicates(
            &mut pal_b, &lab_b, &rgb_b, &mut idx_b, w, h, 0.001
        ));
        assert_eq!(pal_b.rgb.len(), 3, "solid cel-shading patch must survive");
    }
}
