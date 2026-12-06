//! Connected-component despeckle and small-noise absorption helpers for discrete index cleanup.

use crate::alpha::TRANSPARENT_INDEX;
use crate::gradient::GradientMap;
use crate::region::dist_sq_oklab;

/// Minimum connected-component area preserved without thin-stroke or high-contrast dot support.
const MIN_COMPONENT_AREA: usize = 3;

/// Maximum squared Oklab contrast allowing small-component absorption without erasing real dots.
const SPECKLE_CONTRAST_LIMIT_SQ: f32 = 0.06;

#[inline]
fn record_border_vote(border_counts: &mut Vec<(u8, usize)>, n_label: u8) {
    if let Some((_, count)) = border_counts.iter_mut().find(|(c, _)| *c == n_label) {
        *count += 1;
    } else {
        border_counts.push((n_label, 1));
    }
}

#[inline]
fn best_border_label(border_counts: &[(u8, usize)], fallback: u8) -> u8 {
    border_counts
        .iter()
        .copied()
        .max_by(|&(la, ca), &(lb, cb)| ca.cmp(&cb).then_with(|| lb.cmp(&la)))
        .map_or(fallback, |(l, _)| l)
}

#[inline]
fn collect_neighbor_stats(
    indices: &[u8],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    label: u8,
) -> (usize, usize) {
    let mut same_count = 0_usize;
    let mut single_partner = 0_usize;
    if x > 0 {
        let n = y * width + x - 1;
        if indices[n] == label {
            same_count += 1;
            single_partner = n;
        }
    }
    if x + 1 < width {
        let n = y * width + x + 1;
        if indices[n] == label {
            same_count += 1;
            single_partner = n;
        }
    }
    if y > 0 {
        let n = (y - 1) * width + x;
        if indices[n] == label {
            same_count += 1;
            single_partner = n;
        }
    }
    if y + 1 < height {
        let n = (y + 1) * width + x;
        if indices[n] == label {
            same_count += 1;
            single_partner = n;
        }
    }
    (same_count, single_partner)
}

/// Absorbs isolated 1-2 px non-stroke speckles into their most frequent 4-connected neighbor
/// in O(1) auxiliary memory, while protecting `TRANSPARENT_INDEX` and stroke/dot masks.
pub(crate) fn despeckle_components(
    grad_map: &GradientMap,
    indices: &mut [u8],
    width: usize,
    height: usize,
) {
    let total = width * height;
    let mut border_counts: Vec<(u8, usize)> = Vec::with_capacity(8);

    for idx in 0..total {
        let label = indices[idx];
        if label == TRANSPARENT_INDEX
            || grad_map.thin_strokes[idx]
            || grad_map.protected_valleys[idx]
        {
            continue;
        }
        let x = idx % width;
        let y = idx / width;
        let (same_count, partner) = collect_neighbor_stats(indices, x, y, width, height, label);
        if same_count >= MIN_COMPONENT_AREA - 1 {
            continue;
        }

        if same_count == 0 {
            despeckle_singleton(
                indices,
                idx,
                (x, y),
                (width, height),
                label,
                &mut border_counts,
            );
            continue;
        }

        if same_count == 1
            && partner > idx
            && !grad_map.thin_strokes[partner]
            && !grad_map.protected_valleys[partner]
        {
            despeckle_pair(
                indices,
                idx,
                partner,
                (width, height),
                label,
                &mut border_counts,
            );
        }
    }
}

fn despeckle_singleton(
    indices: &mut [u8],
    idx: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    label: u8,
    border_counts: &mut Vec<(u8, usize)>,
) {
    border_counts.clear();
    for n_idx in [
        x.checked_sub(1).map(|nx| y * width + nx),
        (x + 1 < width).then(|| y * width + x + 1),
        y.checked_sub(1).map(|ny| ny * width + x),
        (y + 1 < height).then(|| (y + 1) * width + x),
    ]
    .into_iter()
    .flatten()
    {
        let nl = indices[n_idx];
        if nl != label && nl != TRANSPARENT_INDEX {
            record_border_vote(border_counts, nl);
        }
    }
    if !border_counts.is_empty() {
        indices[idx] = best_border_label(border_counts, label);
    }
}

fn despeckle_pair(
    indices: &mut [u8],
    idx: usize,
    partner: usize,
    (width, height): (usize, usize),
    label: u8,
    border_counts: &mut Vec<(u8, usize)>,
) {
    let x = idx % width;
    let y = idx / width;
    let px = partner % width;
    let py = partner / width;
    let (p_same, _) = collect_neighbor_stats(indices, px, py, width, height, label);
    if p_same != 1 {
        return;
    }
    border_counts.clear();
    for (cx, cy) in [(x, y), (px, py)] {
        for n_idx in [
            cx.checked_sub(1).map(|nx| cy * width + nx),
            (cx + 1 < width).then(|| cy * width + cx + 1),
            cy.checked_sub(1).map(|ny| ny * width + cx),
            (cy + 1 < height).then(|| (cy + 1) * width + cx),
        ]
        .into_iter()
        .flatten()
        {
            let nl = indices[n_idx];
            if nl != label && nl != TRANSPARENT_INDEX {
                record_border_vote(border_counts, nl);
            }
        }
    }
    if !border_counts.is_empty() {
        let replacement = best_border_label(border_counts, label);
        indices[idx] = replacement;
        indices[partner] = replacement;
    }
}

pub(crate) fn absorb_small_components(
    palette_lab: &[[f32; 3]],
    grad_map: &GradientMap,
    indices: &mut [u8],
    width: usize,
    height: usize,
    jpeg_noise_score: f32,
) {
    let total = width * height;
    let base_max = (total / 250_000).clamp(4, 10);
    let noisy_jpeg = jpeg_noise_score >= 0.00055;
    let max_area = if noisy_jpeg {
        (base_max + 12).min(24)
    } else {
        base_max
    };

    let mut visited = vec![0_u8; total];
    let mut queue = std::collections::VecDeque::with_capacity(64);
    let mut component = Vec::with_capacity(max_area + 1);
    let mut border_counts: Vec<(u8, usize)> = Vec::with_capacity(8);

    for start in 0..total {
        if visited[start] != 0 {
            continue;
        }
        let label = indices[start];
        if label == TRANSPARENT_INDEX
            || usize::from(label) >= palette_lab.len()
            || grad_map.thin_strokes[start]
            || grad_map.protected_valleys[start]
        {
            visited[start] = 1;
            continue;
        }
        let protected = trace_small_component(
            start,
            label,
            max_area,
            width,
            height,
            grad_map,
            indices,
            &mut visited,
            &mut queue,
            &mut component,
            &mut border_counts,
        );
        if protected || component.len() > max_area || border_counts.is_empty() {
            continue;
        }
        let replacement = best_border_label(&border_counts, label);
        let Some(&rep_lab) = palette_lab.get(usize::from(replacement)) else {
            continue;
        };
        let total_votes: usize = border_counts.iter().map(|&(_, c)| c).sum();
        let best_votes = border_counts
            .iter()
            .find(|&&(l, _)| l == replacement)
            .map_or(0, |&(_, c)| c);
        let contrast_sq = dist_sq_oklab(palette_lab[usize::from(label)], rep_lab);
        let isolated_in_flat = noisy_jpeg
            && component.len() <= 16
            && total_votes > 0
            && best_votes * 100 >= total_votes * 88
            && contrast_sq <= SPECKLE_CONTRAST_LIMIT_SQ * 2.0;
        if isolated_in_flat || contrast_sq <= SPECKLE_CONTRAST_LIMIT_SQ {
            for &pos in &component {
                indices[pos] = replacement;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_small_component(
    start: usize,
    label: u8,
    max_area: usize,
    width: usize,
    height: usize,
    grad_map: &GradientMap,
    indices: &[u8],
    visited: &mut [u8],
    queue: &mut std::collections::VecDeque<usize>,
    component: &mut Vec<usize>,
    border_counts: &mut Vec<(u8, usize)>,
) -> bool {
    queue.clear();
    component.clear();
    border_counts.clear();
    visited[start] = 1;
    queue.push_back(start);
    let mut protected = false;

    while let Some(curr) = queue.pop_front() {
        if grad_map.thin_strokes[curr] || grad_map.protected_valleys[curr] {
            protected = true;
        }
        if component.len() <= max_area {
            component.push(curr);
        }
        let x = curr % width;
        let y = curr / width;
        for n_idx in [
            x.checked_sub(1).map(|nx| y * width + nx),
            (x + 1 < width).then(|| y * width + x + 1),
            y.checked_sub(1).map(|ny| ny * width + x),
            (y + 1 < height).then(|| (y + 1) * width + x),
        ]
        .into_iter()
        .flatten()
        {
            let nl = indices[n_idx];
            if nl == label {
                if visited[n_idx] == 0 {
                    visited[n_idx] = 1;
                    queue.push_back(n_idx);
                }
            } else if nl != TRANSPARENT_INDEX && !protected && component.len() <= max_area {
                record_border_vote(border_counts, nl);
            }
        }
    }
    protected
}
