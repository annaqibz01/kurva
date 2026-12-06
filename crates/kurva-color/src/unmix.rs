//! Multi-pass wavefront anti-aliasing unmixing over `Transition` and `AlphaState::Edge` pixels.

use kurva_types::ColorRgb;

use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::gradient::{GradientMap, PixelKind};
use crate::palette::{nearest_centroid, PaletteModel};
use crate::unmix_math::{best_among_candidates, linear_rgb, norm_srgb, unmix_dual_pair};
use crate::unmix_ops::{collect_resolved_candidates, find_opposing_labels, try_resolve_pixel};

/// Number of outward wavefront passes across wide 2-3 px anti-aliasing bands.
const WAVEFRONT_PASSES: usize = 3;

/// Assigns opaque `FlatInterior` pixels to nearest Oklab centroid, maps transparent
/// pixels to `TRANSPARENT_INDEX`, and resolves `Transition` / `AlphaState::Edge` pixels
/// via multi-pass linear-light & sRGB unmixing without third-color halos.
pub fn assign_indices(
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    grad_map: &GradientMap,
    alpha: &AlphaMap,
    palette: &PaletteModel,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let total = width * height;
    let mut indices = vec![0_u8; total];
    let mut resolved = vec![false; total];
    let mut unresolved = classify_initial_pixels(
        lab,
        &grad_map.kinds,
        alpha,
        palette,
        &mut indices,
        &mut resolved,
        (width, height),
    );

    let palette_srgb: Vec<[f32; 3]> = palette.rgb.iter().copied().map(norm_srgb).collect();
    let palette_lin: Vec<[f32; 3]> = palette.rgb.iter().copied().map(linear_rgb).collect();
    let mut candidates = Vec::with_capacity(16);
    let mut next_unresolved = Vec::with_capacity(unresolved.len());
    let mut commits: Vec<(usize, u8)> = Vec::with_capacity(unresolved.len());

    for pass in 0..WAVEFRONT_PASSES {
        commits.clear();
        next_unresolved.clear();
        let radius = if pass == 0 { 1_usize } else { 2_usize };

        for &idx in &unresolved {
            let x = idx % width;
            let y = idx / width;
            let base = idx * 3;
            let px_rgb = ColorRgb::new(rgb_bytes[base], rgb_bytes[base + 1], rgb_bytes[base + 2]);
            let colors = (linear_rgb(px_rgb), norm_srgb(px_rgb));

            if let Some(snapped) = try_resolve_pixel(
                (x, y),
                (width, height),
                idx,
                colors,
                lab,
                grad_map,
                alpha,
                &resolved,
                &indices,
                (&palette_lin, &palette_srgb),
                radius,
                &mut candidates,
            ) {
                commits.push((idx, snapped));
            } else {
                next_unresolved.push(idx);
            }
        }

        for &(idx, label) in &commits {
            indices[idx] = label;
            resolved[idx] = true;
        }
        std::mem::swap(&mut unresolved, &mut next_unresolved);
        if unresolved.is_empty() {
            break;
        }
    }

    resolve_remaining_pixels(
        lab,
        rgb_bytes,
        grad_map,
        palette,
        (&palette_lin, &palette_srgb),
        &resolved,
        &unresolved,
        &mut indices,
        &mut candidates,
        (width, height),
    );

    indices
}

fn classify_initial_pixels(
    lab: &[[f32; 3]],
    kinds: &[PixelKind],
    alpha: &AlphaMap,
    palette: &PaletteModel,
    indices: &mut [u8],
    resolved: &mut [bool],
    (width, height): (usize, usize),
) -> Vec<usize> {
    let total = width * height;
    if total >= 262_144 && height > 1 {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1);
        let chunk = total.div_ceil(threads);
        let mut buckets: Vec<Vec<usize>> = (0..total.div_ceil(chunk)).map(|_| Vec::new()).collect();
        std::thread::scope(|scope| {
            let pal_lab = &palette.lab;
            for (ci, (((idx_dst, res_dst), (lab_src, (kind_src, a_src))), u_slot)) in indices
                .chunks_mut(chunk)
                .zip(resolved.chunks_mut(chunk))
                .zip(
                    lab.chunks(chunk)
                        .zip(kinds.chunks(chunk).zip(alpha.states.chunks(chunk))),
                )
                .zip(buckets.iter_mut())
                .enumerate()
            {
                let base = ci * chunk;
                scope.spawn(move || {
                    for i in 0..idx_dst.len() {
                        if a_src[i] == AlphaState::Transparent {
                            idx_dst[i] = TRANSPARENT_INDEX;
                            res_dst[i] = true;
                        } else if kind_src[i] == PixelKind::FlatInterior
                            && a_src[i] == AlphaState::Opaque
                        {
                            idx_dst[i] = nearest_centroid(lab_src[i], pal_lab) as u8;
                            res_dst[i] = true;
                        } else {
                            u_slot.push(base + i);
                        }
                    }
                });
            }
        });
        let total_u: usize = buckets.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total_u);
        for b in buckets {
            merged.extend(b);
        }
        return merged;
    }

    let mut list = Vec::new();
    for i in 0..total {
        if alpha.states[i] == AlphaState::Transparent {
            indices[i] = TRANSPARENT_INDEX;
            resolved[i] = true;
        } else if kinds[i] == PixelKind::FlatInterior && alpha.states[i] == AlphaState::Opaque {
            indices[i] = nearest_centroid(lab[i], &palette.lab) as u8;
            resolved[i] = true;
        } else {
            list.push(i);
        }
    }
    list
}

#[allow(clippy::too_many_arguments)]
fn resolve_remaining_pixels(
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    grad_map: &GradientMap,
    palette: &PaletteModel,
    (palette_lin, palette_srgb): (&[[f32; 3]], &[[f32; 3]]),
    resolved: &[bool],
    unresolved: &[usize],
    indices: &mut [u8],
    candidates: &mut Vec<u8>,
    (width, height): (usize, usize),
) {
    for &idx in unresolved {
        let x = idx % width;
        let y = idx / width;
        if grad_map.magnitudes[idx] > 1e-6 {
            if let Some((la, lb)) = find_opposing_labels(
                (x, y),
                (width, height),
                lab,
                grad_map,
                resolved,
                indices,
                grad_map.normal_at(idx),
            ) {
                let base = idx * 3;
                let px_rgb =
                    ColorRgb::new(rgb_bytes[base], rgb_bytes[base + 1], rgb_bytes[base + 2]);
                if let Some(snapped) = unmix_dual_pair(
                    linear_rgb(px_rgb),
                    norm_srgb(px_rgb),
                    &[la, lb],
                    palette_lin,
                    palette_srgb,
                ) {
                    indices[idx] = snapped;
                    continue;
                }
            }
        }
        collect_resolved_candidates(
            (x, y),
            (width, height),
            grad_map,
            resolved,
            indices,
            2,
            candidates,
        );
        if candidates.len() >= 2 {
            let base = idx * 3;
            let px_rgb = ColorRgb::new(rgb_bytes[base], rgb_bytes[base + 1], rgb_bytes[base + 2]);
            if let Some(snapped) = unmix_dual_pair(
                linear_rgb(px_rgb),
                norm_srgb(px_rgb),
                candidates,
                palette_lin,
                palette_srgb,
            ) {
                indices[idx] = snapped;
                continue;
            }
        }
        if !candidates.is_empty() {
            indices[idx] = best_among_candidates(lab[idx], candidates, &palette.lab);
        } else {
            indices[idx] = nearest_centroid(lab[idx], &palette.lab) as u8;
        }
    }
}
