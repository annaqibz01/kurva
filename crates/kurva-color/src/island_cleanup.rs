//! Iterative connected-component micro-island absorption with thin-stroke protection.

use std::collections::{BTreeMap, VecDeque};

use kurva_types::{Oklab, TRANSPARENT_INDEX};

/// Connected-component summary extracted over the indexed label map.
#[derive(Debug, Clone)]
pub struct RegionComponent {
    /// Deterministic region ID (assigned in row-major discovery order).
    pub id: u32,
    /// Palette index shared by every pixel in this component.
    pub label: u8,
    /// Member pixel offsets into the row-major buffer.
    pub pixels: Vec<usize>,
    /// Inclusive-exclusive bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox: [u32; 4],
}

/// Extract 4-connected opaque regions in deterministic row-major order (iterative BFS).
pub fn extract_components(width: u32, height: u32, indices: &[u8]) -> Vec<RegionComponent> {
    let w = width as usize;
    let h = height as usize;
    let mut visited = vec![false; indices.len()];
    let mut queue = VecDeque::new();
    let mut regions = Vec::new();

    for start in 0..indices.len() {
        let label = indices[start];
        if visited[start] || label == TRANSPARENT_INDEX {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);

        let mut pixels = Vec::new();
        let mut min_x = (start % w) as u32;
        let mut max_x = min_x + 1;
        let mut min_y = (start / w) as u32;
        let mut max_y = min_y + 1;

        while let Some(cur) = queue.pop_front() {
            pixels.push(cur);
            let cx = cur % w;
            let cy = cur / w;
            min_x = min_x.min(cx as u32);
            max_x = max_x.max(cx as u32 + 1);
            min_y = min_y.min(cy as u32);
            max_y = max_y.max(cy as u32 + 1);

            if cx > 0 {
                enqueue_if_match(cur - 1, label, indices, &mut visited, &mut queue);
            }
            if cx + 1 < w {
                enqueue_if_match(cur + 1, label, indices, &mut visited, &mut queue);
            }
            if cy > 0 {
                enqueue_if_match(cur - w, label, indices, &mut visited, &mut queue);
            }
            if cy + 1 < h {
                enqueue_if_match(cur + w, label, indices, &mut visited, &mut queue);
            }
        }

        regions.push(RegionComponent {
            id: regions.len() as u32,
            label,
            pixels,
            bbox: [min_x, min_y, max_x, max_y],
        });
    }

    regions
}

#[inline]
fn enqueue_if_match(
    idx: usize,
    label: u8,
    indices: &[u8],
    visited: &mut [bool],
    queue: &mut VecDeque<usize>,
) {
    if !visited[idx] && indices[idx] == label {
        visited[idx] = true;
        queue.push_back(idx);
    }
}

/// Absorb micro-islands smaller than `min_area` into their strongest-border neighbor.
///
/// Runs up to 2 bounded passes (CWE-835). Isolated islands touching `stroke_mask` with a
/// single surrounding neighbor and high contrast are preserved so fine typography remains intact.
pub fn cleanup_micro_islands(
    width: u32,
    height: u32,
    palette: &[Oklab],
    indices: &mut [u8],
    stroke_mask: &[bool],
    min_area: usize,
) -> usize {
    if min_area <= 1 || palette.is_empty() {
        return 0;
    }
    let w = width as usize;
    let h = height as usize;
    let mut total_absorbed = 0usize;

    for _ in 0..2 {
        let regions = extract_components(width, height, indices);
        let mut absorbed = 0usize;

        for comp in regions {
            if comp.pixels.len() >= min_area {
                continue;
            }
            let (neighbor_opt, distinct_neighbors) = neighbor_summary(&comp, w, h, indices);
            let Some(neighbor) = neighbor_opt else {
                continue;
            };
            let is_stroke = comp.pixels.iter().any(|&p| stroke_mask[p]);
            if is_stroke && comp.pixels.len() >= 2 && distinct_neighbors == 1 {
                let contrast = palette[comp.label as usize].dist(palette[neighbor as usize]);
                if contrast > 0.22 {
                    continue;
                }
            }
            for p in comp.pixels {
                indices[p] = neighbor;
            }
            absorbed += 1;
        }

        total_absorbed += absorbed;
        if absorbed == 0 {
            break;
        }
    }

    total_absorbed
}

fn neighbor_summary(
    comp: &RegionComponent,
    w: usize,
    h: usize,
    indices: &[u8],
) -> (Option<u8>, usize) {
    let mut border_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for &p in &comp.pixels {
        let x = p % w;
        let y = p / w;
        if x > 0 {
            record_neighbor(indices[p - 1], comp.label, &mut border_counts);
        }
        if x + 1 < w {
            record_neighbor(indices[p + 1], comp.label, &mut border_counts);
        }
        if y > 0 {
            record_neighbor(indices[p - w], comp.label, &mut border_counts);
        }
        if y + 1 < h {
            record_neighbor(indices[p + w], comp.label, &mut border_counts);
        }
    }

    let distinct = border_counts.len();
    let best = border_counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(label, _)| label);
    (best, distinct)
}

#[inline]
fn record_neighbor(nb: u8, self_label: u8, counts: &mut BTreeMap<u8, usize>) {
    if nb != self_label && nb != TRANSPARENT_INDEX {
        *counts.entry(nb).or_insert(0) += 1;
    }
}
