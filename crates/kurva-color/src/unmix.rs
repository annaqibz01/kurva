//! Multi-pass wavefront anti-aliasing unmixing over `Transition` and `AlphaState::Edge` pixels.

use kurva_types::ColorRgb;

use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::gradient::{GradientMap, PixelKind};
use crate::palette::{nearest_centroid, PaletteModel};
use crate::unmix_math::{best_among_candidates, linear_rgb, norm_srgb, unmix_dual_pair};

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
    let kinds = &grad_map.kinds;
    let total = width * height;
    let mut indices = vec![0_u8; total];
    let mut resolved = vec![false; total];
    let mut unresolved = if total >= 262_144 && height > 1 {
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
        merged
    } else {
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
    };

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
            let c_srgb = norm_srgb(px_rgb);
            let c_lin = linear_rgb(px_rgb);

            if let Some(snapped) = try_resolve_pixel(
                (x, y),
                (width, height),
                idx,
                (c_lin, c_srgb),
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

    for idx in unresolved {
        let x = idx % width;
        let y = idx / width;
        if grad_map.magnitudes[idx] > 1e-6 {
            if let Some((la, lb)) = find_opposing_labels(
                (x, y),
                (width, height),
                lab,
                grad_map,
                &resolved,
                &indices,
                grad_map.normals[idx],
            ) {
                let base = idx * 3;
                let px_rgb =
                    ColorRgb::new(rgb_bytes[base], rgb_bytes[base + 1], rgb_bytes[base + 2]);
                if let Some(snapped) = unmix_dual_pair(
                    linear_rgb(px_rgb),
                    norm_srgb(px_rgb),
                    &[la, lb],
                    &palette_lin,
                    &palette_srgb,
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
            &resolved,
            &indices,
            2,
            &mut candidates,
        );
        if candidates.len() >= 2 {
            let base = idx * 3;
            let px_rgb = ColorRgb::new(rgb_bytes[base], rgb_bytes[base + 1], rgb_bytes[base + 2]);
            if let Some(snapped) = unmix_dual_pair(
                linear_rgb(px_rgb),
                norm_srgb(px_rgb),
                &candidates,
                &palette_lin,
                &palette_srgb,
            ) {
                indices[idx] = snapped;
                continue;
            }
        }
        if !candidates.is_empty() {
            indices[idx] = best_among_candidates(lab[idx], &candidates, &palette.lab);
        } else {
            indices[idx] = nearest_centroid(lab[idx], &palette.lab) as u8;
        }
    }

    indices
}

#[allow(clippy::too_many_arguments)]
fn try_resolve_pixel(
    center: (usize, usize),
    dims: (usize, usize),
    idx: usize,
    colors: ([f32; 3], [f32; 3]),
    lab: &[[f32; 3]],
    grad_map: &GradientMap,
    alpha: &AlphaMap,
    resolved: &[bool],
    indices: &[u8],
    palettes: (&[[f32; 3]], &[[f32; 3]]),
    radius: usize,
    candidates: &mut Vec<u8>,
) -> Option<u8> {
    let (c_lin, c_srgb) = colors;
    let (palette_lin, palette_srgb) = palettes;

    if grad_map.magnitudes[idx] > 1e-6 {
        if let Some((la, lb)) = find_opposing_labels(
            center,
            dims,
            lab,
            grad_map,
            resolved,
            indices,
            grad_map.normals[idx],
        ) {
            if let Some(snapped) =
                unmix_dual_pair(c_lin, c_srgb, &[la, lb], palette_lin, palette_srgb)
            {
                return Some(snapped);
            }
        }
    }

    collect_resolved_candidates(center, dims, grad_map, resolved, indices, 1, candidates);
    if candidates.len() < 2 && radius > 1 {
        collect_resolved_candidates(
            center, dims, grad_map, resolved, indices, radius, candidates,
        );
    }
    if candidates.len() >= 2 {
        if let Some(snapped) = unmix_dual_pair(c_lin, c_srgb, candidates, palette_lin, palette_srgb)
        {
            return Some(snapped);
        }
    } else if candidates.len() == 1
        && (alpha.states[idx] == AlphaState::Edge || radius > 1)
        && !grad_map.protected_valleys[idx]
    {
        return Some(candidates[0]);
    }
    None
}

fn step_along_normal(
    center: (usize, usize),
    dims: (usize, usize),
    lab: &[[f32; 3]],
    grad_map: &GradientMap,
    resolved: &[bool],
    indices: &[u8],
    dir: [f32; 2],
) -> Option<u8> {
    let (cx, cy) = (center.0 as f32, center.1 as f32);
    let (w, h) = (dims.0 as isize, dims.1 as isize);
    let c_idx = center.1 * dims.0 + center.0;
    let c_lab = lab[c_idx];
    let mut first_dir: Option<[f32; 3]> = None;
    let mut fallback: Option<u8> = None;

    for step in [1.0_f32, 2.0_f32, 3.0_f32] {
        let px = (cx + step * dir[0]).round() as isize;
        let py = (cy + step * dir[1]).round() as isize;
        if px < 0 || py < 0 || px >= w || py >= h {
            continue;
        }
        let n_idx = py as usize * dims.0 + px as usize;
        if n_idx == c_idx {
            continue;
        }
        let s_lab = lab[n_idx];
        let delta = [
            s_lab[0] - c_lab[0],
            s_lab[1] - c_lab[1],
            s_lab[2] - c_lab[2],
        ];
        let d2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
        if let Some(fd) = first_dir {
            if delta[0] * fd[0] + delta[1] * fd[1] + delta[2] * fd[2] <= 0.0 && d2 >= 0.008 {
                break;
            }
        } else if d2 >= 0.008 {
            first_dir = Some(delta);
        }

        let label = indices[n_idx];
        if resolved[n_idx] && label != TRANSPARENT_INDEX {
            if grad_map.kinds[n_idx] == PixelKind::FlatInterior {
                return Some(label);
            }
            if fallback.is_none() && step <= 2.0 {
                fallback = Some(label);
            }
        }
    }
    fallback
}

fn find_opposing_labels(
    center: (usize, usize),
    dims: (usize, usize),
    lab: &[[f32; 3]],
    grad_map: &GradientMap,
    resolved: &[bool],
    indices: &[u8],
    normal: [f32; 2],
) -> Option<(u8, u8)> {
    if normal[0] * normal[0] + normal[1] * normal[1] < 0.25 {
        return None;
    }
    let pos = step_along_normal(center, dims, lab, grad_map, resolved, indices, normal)?;
    let neg = step_along_normal(
        center,
        dims,
        lab,
        grad_map,
        resolved,
        indices,
        [-normal[0], -normal[1]],
    )?;
    (pos != neg).then_some((pos, neg))
}

fn collect_resolved_candidates(
    center: (usize, usize),
    dims: (usize, usize),
    grad_map: &GradientMap,
    resolved: &[bool],
    indices: &[u8],
    radius: usize,
    out: &mut Vec<u8>,
) {
    let (cx, cy) = center;
    let (width, height) = dims;
    out.clear();
    let x0 = cx.saturating_sub(radius);
    let x1 = (cx + radius).min(width - 1);
    let y0 = cy.saturating_sub(radius);
    let y1 = (cy + radius).min(height - 1);

    for ny in y0..=y1 {
        for nx in x0..=x1 {
            let n_idx = ny * width + nx;
            let label = indices[n_idx];
            if resolved[n_idx]
                && grad_map.kinds[n_idx] == PixelKind::FlatInterior
                && !grad_map.thin_strokes[n_idx]
                && label != TRANSPARENT_INDEX
                && !out.contains(&label)
            {
                out.push(label);
            }
        }
    }
    if out.len() >= 2 {
        return;
    }
    for ny in y0..=y1 {
        for nx in x0..=x1 {
            let n_idx = ny * width + nx;
            let label = indices[n_idx];
            if resolved[n_idx] && label != TRANSPARENT_INDEX && !out.contains(&label) {
                out.push(label);
            }
        }
    }
}
