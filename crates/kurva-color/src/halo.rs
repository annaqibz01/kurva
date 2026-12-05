//! Spatial-collinear anti-aliasing halo detection and palette pruning.

use crate::alpha::TRANSPARENT_INDEX;
use crate::palette::PaletteModel;
use crate::unmix_math::{linear_rgb, norm_srgb};

/// Maximum fraction of opaque pixels a candidate color may occupy to be considered a halo.
const MAX_HALO_AREA_FRACTION: f32 = 0.04;

/// Maximum normalized perpendicular residual (`~18/255`) for collinear halo matching.
const HALO_RESIDUAL_TOL_SQ: f32 = (18.0 / 255.0) * (18.0 / 255.0);

/// Removes small palette entries whose pixels lie collinearly between two larger palette
/// colors and appear predominantly along transitions touching those parent colors.
///
/// Returns `true` if at least one halo entry was pruned from `palette`.
pub fn prune_collinear_halos(
    palette: &mut PaletteModel,
    indices: &[u8],
    width: usize,
    height: usize,
) -> bool {
    let n = palette.rgb.len();
    if n < 3 || width < 3 || height < 3 {
        return false;
    }

    let mut counts = vec![0_usize; n];
    let mut opaque_total = 0_usize;
    for &idx in indices {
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
        let Some((pa, pb)) = find_collinear_parents(h, &counts, &keep, &pal_lin, &pal_srgb) else {
            continue;
        };
        if has_boundary_halo_support(h as u8, pa as u8, pb as u8, indices, width, height) {
            keep[h] = false;
        }
    }

    if keep.iter().all(|&k| k) {
        return false;
    }

    let mut new_lab = Vec::with_capacity(n);
    let mut new_rgb = Vec::with_capacity(n);
    for i in 0..n {
        if keep[i] {
            new_lab.push(palette.lab[i]);
            new_rgb.push(palette.rgb[i]);
        }
    }
    if new_rgb.is_empty() {
        return false;
    }
    palette.lab = new_lab;
    palette.rgb = new_rgb;
    true
}

fn find_collinear_parents(
    h: usize,
    counts: &[usize],
    keep: &[bool],
    pal_lin: &[[f32; 3]],
    pal_srgb: &[[f32; 3]],
) -> Option<(usize, usize)> {
    let ch_lin = pal_lin[h];
    let ch_srgb = pal_srgb[h];
    let n = counts.len();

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
                return Some((a, b));
            }
        }
    }
    None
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

/// Checks that `h` lacks a solid interior core and touches parent labels `pa`/`pb` nearby.
fn has_boundary_halo_support(
    h: u8,
    pa: u8,
    pb: u8,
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
            let mut touches_a = false;
            let mut touches_b = false;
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
                    }
                    if nl == pa {
                        touches_a = true;
                    }
                    if nl == pb {
                        touches_b = true;
                    }
                }
            }
            if touches_a && touches_b {
                border_to_parents += 1;
            }
            if all_same && x >= 2 && y >= 2 && x + 2 < width && y + 2 < height {
                solid_core += 1;
            }
        }
    }

    total_h > 0 && solid_core * 10 <= total_h && border_to_parents * 10 >= total_h * 6
}
