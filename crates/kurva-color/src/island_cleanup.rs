//! Iterative connected-component micro-island absorption with thin-stroke protection.

use std::collections::{BTreeMap, VecDeque};

use kurva_types::TRANSPARENT_INDEX;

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

/// Remove dead palette entries (population `0`) and canonically re-index `indices`.
///
/// Preserves relative palette order and leaves `TRANSPARENT_INDEX` untouched.
pub fn prune_unused_palette_entries(
    palette_rgb: &mut Vec<kurva_types::ColorRgb>,
    indices: &mut [u8],
) -> usize {
    if palette_rgb.is_empty() {
        return 0;
    }
    let mut used = [false; 256];
    for &lbl in indices.iter() {
        if lbl != TRANSPARENT_INDEX {
            used[lbl as usize] = true;
        }
    }

    let mut remap = [TRANSPARENT_INDEX; 256];
    let mut new_pal = Vec::with_capacity(palette_rgb.len());
    let mut removed = 0usize;
    for (old_idx, &color) in palette_rgb.iter().enumerate() {
        if old_idx < 255 && used[old_idx] {
            remap[old_idx] = new_pal.len() as u8;
            new_pal.push(color);
        } else {
            removed += 1;
        }
    }

    if removed > 0 {
        for lbl in indices.iter_mut() {
            if *lbl != TRANSPARENT_INDEX {
                *lbl = remap[*lbl as usize];
            }
        }
        *palette_rgb = new_pal;
    }
    removed
}

/// Absorb micro-islands smaller than `min_area` into their strongest-border neighbor.
///
/// Runs up to 3 bounded passes (CWE-835). Isolated islands touching `stroke_mask` with a
/// single surrounding neighbor are preserved only when their sRGB distance exceeds the
/// bounded noise-aware contrast threshold (`max(64, noise_floor_srgb * 4)`).
pub fn cleanup_micro_islands(
    width: u32,
    height: u32,
    palette_rgb: &[kurva_types::ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    min_area: usize,
    noise_floor_srgb: f32,
) -> usize {
    if min_area <= 1 || palette_rgb.is_empty() {
        return 0;
    }
    let w = width as usize;
    let h = height as usize;
    let mut total_absorbed = 0usize;
    let min_stroke_contrast = (noise_floor_srgb * 4.0).max(64.0);
    let min_stroke_contrast_sq = (min_stroke_contrast * min_stroke_contrast) as u32;

    for _ in 0..3 {
        let regions = extract_components(width, height, indices);
        let mut absorbed = 0usize;

        for comp in regions {
            if comp.pixels.len() > min_area {
                continue;
            }
            let (neighbor_opt, distinct_neighbors) = neighbor_summary(&comp, w, h, indices);
            let Some(neighbor) = neighbor_opt else {
                continue;
            };
            let is_stroke = comp.pixels.iter().any(|&p| stroke_mask[p]);
            if is_stroke && comp.pixels.len() >= 2 && distinct_neighbors == 1 {
                let c_self = palette_rgb[comp.label as usize];
                let c_nb = palette_rgb[neighbor as usize];
                let d_sq = crate::colorspace::srgb_dist_sq(
                    [c_self.r, c_self.g, c_self.b],
                    [c_nb.r, c_nb.g, c_nb.b],
                );
                if d_sq > min_stroke_contrast_sq && comp.pixels.len() >= 4 {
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

/// Absorb small opaque components (`area <= max_area`) sandwiched between at least two
/// neighboring regions that are each at least `min_neighbor_ratio` times larger.
///
/// Targets JPEG ringing slivers (e.g., 3..=24 px along high-contrast navy-white boundaries)
/// while leaving genuine standalone accents (e.g., 199 px yellow dot) untouched.
pub fn absorb_sandwiched_speckles(
    width: u32,
    height: u32,
    indices: &mut [u8],
    max_area: usize,
    min_neighbor_ratio: usize,
) -> usize {
    let w = width as usize;
    let h = height as usize;
    let mut total_absorbed = 0usize;

    for _ in 0..2 {
        let regions = extract_components(width, height, indices);
        let (comp_map, areas, labels) = build_component_lookup(indices.len(), &regions);
        let mut absorbed = 0usize;

        for comp in &regions {
            let area = comp.pixels.len();
            if area > max_area {
                continue;
            }
            let Some(target_label) = find_sandwich_target(
                comp,
                w,
                h,
                &comp_map,
                &areas,
                &labels,
                area.saturating_mul(min_neighbor_ratio),
            ) else {
                continue;
            };
            for &p in &comp.pixels {
                indices[p] = target_label;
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

/// Count remaining boundary-sandwiched speckles (`area <= max_area`, `>= 2` larger neighbors).
pub fn count_sandwiched_speckles(
    width: u32,
    height: u32,
    indices: &[u8],
    max_area: usize,
    min_neighbor_ratio: usize,
) -> usize {
    let w = width as usize;
    let h = height as usize;
    let regions = extract_components(width, height, indices);
    let (comp_map, areas, labels) = build_component_lookup(indices.len(), &regions);

    regions
        .iter()
        .filter(|comp| {
            let area = comp.pixels.len();
            area <= max_area
                && find_sandwich_target(
                    comp,
                    w,
                    h,
                    &comp_map,
                    &areas,
                    &labels,
                    area.saturating_mul(min_neighbor_ratio),
                )
                .is_some()
        })
        .count()
}

fn build_component_lookup(
    len: usize,
    regions: &[RegionComponent],
) -> (Vec<u32>, Vec<usize>, Vec<u8>) {
    let mut comp_map = vec![u32::MAX; len];
    let mut areas = Vec::with_capacity(regions.len());
    let mut labels = Vec::with_capacity(regions.len());
    for comp in regions {
        areas.push(comp.pixels.len());
        labels.push(comp.label);
        for &p in &comp.pixels {
            comp_map[p] = comp.id;
        }
    }
    (comp_map, areas, labels)
}

fn find_sandwich_target(
    comp: &RegionComponent,
    w: usize,
    h: usize,
    comp_map: &[u32],
    areas: &[usize],
    labels: &[u8],
    min_nb_area: usize,
) -> Option<u8> {
    let mut borders: BTreeMap<u32, usize> = BTreeMap::new();
    for &p in &comp.pixels {
        let x = p % w;
        let y = p / w;
        let nbs = [
            (x > 0).then_some(p.saturating_sub(1)),
            (x + 1 < w).then_some(p + 1),
            (y > 0).then_some(p.saturating_sub(w)),
            (y + 1 < h).then_some(p + w),
        ];
        for np in nbs.into_iter().flatten() {
            let cid = comp_map[np];
            if cid != u32::MAX && cid != comp.id {
                *borders.entry(cid).or_insert(0) += 1;
            }
        }
    }

    let large_count = borders
        .keys()
        .filter(|&&cid| areas[cid as usize] >= min_nb_area)
        .count();
    if large_count < 2 {
        return None;
    }

    borders
        .into_iter()
        .filter(|&(cid, _)| areas[cid as usize] >= min_nb_area)
        .max_by(|&(cid_a, ba), &(cid_b, bb)| {
            ba.cmp(&bb)
                .then_with(|| areas[cid_a as usize].cmp(&areas[cid_b as usize]))
                .then_with(|| labels[cid_b as usize].cmp(&labels[cid_a as usize]))
        })
        .map(|(cid, _)| labels[cid as usize])
}
