//! Neighborhood traversal, gradient-normal anchor lookup, and candidate resolution for AA unmixing.

use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::gradient::{GradientMap, PixelKind};
use crate::unmix_math::unmix_dual_pair;

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_pixel(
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
            grad_map.normal_at(idx),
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
    if candidates.len() >= 3 {
        let mut n_labs = [[0.0_f32; 3]; 8];
        let mut n_len = 0usize;
        let (w, h) = (dims.0 as isize, dims.1 as isize);
        for dy in -1..=1_isize {
            for dx in -1..=1_isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (nx, ny) = (center.0 as isize + dx, center.1 as isize + dy);
                if nx >= 0 && nx < w && ny >= 0 && ny < h && n_len < 8 {
                    n_labs[n_len] = lab[ny as usize * dims.0 + nx as usize];
                    n_len += 1;
                }
            }
        }
        if let Some(snapped) = crate::unmix_simplex::unmix_ternary_simplex(
            c_lin,
            lab[idx],
            candidates,
            palette_lin,
            &n_labs[..n_len],
        ) {
            return Some(snapped);
        }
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

pub(crate) fn find_opposing_labels(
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

pub(crate) fn collect_resolved_candidates(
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
