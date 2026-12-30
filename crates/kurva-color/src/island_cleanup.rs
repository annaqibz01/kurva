//! Iterative connected-component micro-island absorption with thin-stroke protection
//! and zero-reallocation reusable BFS buffers.

use std::collections::BTreeMap;

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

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

/// Reusable scratch buffers for zero-reallocation connected-component extraction.
#[derive(Debug, Default)]
pub struct ComponentWorkspace {
    /// Component ID per pixel (`u32::MAX` = unvisited or transparent).
    pub comp_map: Vec<u32>,
    /// Flat FIFO BFS queue (`u32` pixel indices with monotonic read head).
    queue: Vec<u32>,
}

impl ComponentWorkspace {
    /// Allocate workspace sized for `len` pixels.
    pub fn with_len(len: usize) -> Self {
        Self {
            comp_map: vec![u32::MAX; len],
            queue: Vec::with_capacity(len.min(65_536)),
        }
    }

    #[inline]
    fn ensure_len(&mut self, len: usize) {
        if self.comp_map.len() != len {
            self.comp_map.resize(len, u32::MAX);
        }
        self.comp_map.fill(u32::MAX);
    }
}

/// Extract 4-connected opaque regions in deterministic row-major order (iterative BFS).
pub fn extract_components(width: u32, height: u32, indices: &[u8]) -> Vec<RegionComponent> {
    let mut ws = ComponentWorkspace::with_len(indices.len());
    extract_components_into(width, height, indices, &mut ws)
}

/// Extract 4-connected opaque regions into a reusable [`ComponentWorkspace`], populating
/// `ws.comp_map` in the same single pass so callers never rebuild a separate lookup map.
pub fn extract_components_into(
    width: u32,
    height: u32,
    indices: &[u8],
    ws: &mut ComponentWorkspace,
) -> Vec<RegionComponent> {
    let w = width as usize;
    let h = height as usize;
    let n = indices.len();
    ws.ensure_len(n);
    let mut regions = Vec::new();
    let comp_map = &mut ws.comp_map;
    let queue = &mut ws.queue;

    for y0 in 0..h {
        let row0 = y0 * w;
        for x0 in 0..w {
            let start = row0 + x0;
            let label = indices[start];
            if label == TRANSPARENT_INDEX || comp_map[start] != u32::MAX {
                continue;
            }
            let cid = regions.len() as u32;
            comp_map[start] = cid;
            queue.clear();
            queue.push(start as u32);
            let mut head = 0usize;

            let mut min_x = x0 as u32;
            let mut max_x = min_x + 1;
            let mut min_y = y0 as u32;
            let mut max_y = min_y + 1;

            while head < queue.len() {
                let cur = queue[head] as usize;
                head += 1;
                let cy = cur / w;
                let cx = cur - cy * w;
                let cx32 = cx as u32;
                let cy32 = cy as u32;
                if cx32 < min_x {
                    min_x = cx32;
                } else if cx32 + 1 > max_x {
                    max_x = cx32 + 1;
                }
                if cy32 < min_y {
                    min_y = cy32;
                } else if cy32 + 1 > max_y {
                    max_y = cy32 + 1;
                }

                if cx > 0 {
                    let nb = cur - 1;
                    if indices[nb] == label && comp_map[nb] == u32::MAX {
                        comp_map[nb] = cid;
                        queue.push(nb as u32);
                    }
                }
                if cx + 1 < w {
                    let nb = cur + 1;
                    if indices[nb] == label && comp_map[nb] == u32::MAX {
                        comp_map[nb] = cid;
                        queue.push(nb as u32);
                    }
                }
                if cy > 0 {
                    let nb = cur - w;
                    if indices[nb] == label && comp_map[nb] == u32::MAX {
                        comp_map[nb] = cid;
                        queue.push(nb as u32);
                    }
                }
                if cy + 1 < h {
                    let nb = cur + w;
                    if indices[nb] == label && comp_map[nb] == u32::MAX {
                        comp_map[nb] = cid;
                        queue.push(nb as u32);
                    }
                }
            }

            let mut pixels = Vec::with_capacity(queue.len());
            pixels.extend(queue.iter().map(|&p| p as usize));
            regions.push(RegionComponent {
                id: cid,
                label,
                pixels,
                bbox: [min_x, min_y, max_x, max_y],
            });
        }
    }

    regions
}

/// Remove dead palette entries (population `0`) and canonically re-index `indices`.
///
/// Preserves relative palette order and leaves `TRANSPARENT_INDEX` untouched.
pub fn prune_unused_palette_entries(palette_rgb: &mut Vec<ColorRgb>, indices: &mut [u8]) -> usize {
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
pub fn cleanup_micro_islands(
    width: u32,
    height: u32,
    palette_rgb: &[ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    min_area: usize,
    noise_floor_srgb: f32,
) -> usize {
    let mut ws = ComponentWorkspace::with_len(indices.len());
    let (absorbed, _) = cleanup_micro_islands_with_ws(
        width,
        height,
        palette_rgb,
        indices,
        stroke_mask,
        min_area,
        noise_floor_srgb,
        &mut ws,
    );
    absorbed
}

/// Combined micro-island cleanup + sandwiched-speckle absorption reusing one [`ComponentWorkspace`]
/// and returning the final valid region list for downstream gradient detection.
#[allow(clippy::too_many_arguments)]
pub fn cleanup_and_extract_regions(
    width: u32,
    height: u32,
    palette_rgb: &[ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    min_area: usize,
    noise_floor_srgb: f32,
    max_speckle_area: usize,
    min_neighbor_ratio: usize,
) -> Vec<RegionComponent> {
    let mut ws = ComponentWorkspace::with_len(indices.len());
    let (_, regions_opt) = cleanup_micro_islands_with_ws(
        width,
        height,
        palette_rgb,
        indices,
        stroke_mask,
        min_area,
        noise_floor_srgb,
        &mut ws,
    );
    let mut regions =
        regions_opt.unwrap_or_else(|| extract_components_into(width, height, indices, &mut ws));
    let w = width as usize;
    let h = height as usize;

    for _ in 0..2 {
        let areas: Vec<usize> = regions.iter().map(|r| r.pixels.len()).collect();
        let labels: Vec<u8> = regions.iter().map(|r| r.label).collect();
        let mut absorbed = 0usize;

        for comp in &regions {
            let area = comp.pixels.len();
            if area > max_speckle_area {
                continue;
            }
            let Some(target_label) = find_sandwich_target(
                comp,
                w,
                h,
                &ws.comp_map,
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

        if absorbed == 0 {
            break;
        }
        regions = extract_components_into(width, height, indices, &mut ws);
    }

    regions
}

#[allow(clippy::too_many_arguments)]
fn cleanup_micro_islands_with_ws(
    width: u32,
    height: u32,
    palette_rgb: &[ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    min_area: usize,
    noise_floor_srgb: f32,
    ws: &mut ComponentWorkspace,
) -> (usize, Option<Vec<RegionComponent>>) {
    if min_area <= 1 || palette_rgb.is_empty() {
        return (0, None);
    }
    let w = width as usize;
    let h = height as usize;
    let mut total_absorbed = 0usize;
    let min_stroke_contrast = (noise_floor_srgb * 4.0).max(64.0);
    let min_stroke_contrast_sq = (min_stroke_contrast * min_stroke_contrast) as u32;

    for _ in 0..3 {
        let regions = extract_components_into(width, height, indices, ws);
        let mut absorbed = 0usize;

        for comp in &regions {
            if comp.pixels.len() > min_area {
                continue;
            }
            let (neighbor_opt, distinct_neighbors) = neighbor_summary(comp, w, h, indices);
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
            for &p in &comp.pixels {
                indices[p] = neighbor;
            }
            absorbed += 1;
        }

        total_absorbed += absorbed;
        if absorbed == 0 {
            return (total_absorbed, Some(regions));
        }
    }

    (total_absorbed, None)
}

fn neighbor_summary(
    comp: &RegionComponent,
    w: usize,
    h: usize,
    indices: &[u8],
) -> (Option<u8>, usize) {
    let mut border_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for &p in &comp.pixels {
        let y = p / w;
        let x = p - y * w;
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
pub fn absorb_sandwiched_speckles(
    width: u32,
    height: u32,
    indices: &mut [u8],
    max_area: usize,
    min_neighbor_ratio: usize,
) -> usize {
    let w = width as usize;
    let h = height as usize;
    let mut ws = ComponentWorkspace::with_len(indices.len());
    let mut total_absorbed = 0usize;

    for _ in 0..2 {
        let regions = extract_components_into(width, height, indices, &mut ws);
        let areas: Vec<usize> = regions.iter().map(|r| r.pixels.len()).collect();
        let labels: Vec<u8> = regions.iter().map(|r| r.label).collect();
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
                &ws.comp_map,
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
    let mut ws = ComponentWorkspace::with_len(indices.len());
    let regions = extract_components_into(width, height, indices, &mut ws);
    let areas: Vec<usize> = regions.iter().map(|r| r.pixels.len()).collect();
    let labels: Vec<u8> = regions.iter().map(|r| r.label).collect();

    regions
        .iter()
        .filter(|comp| {
            let area = comp.pixels.len();
            area <= max_area
                && find_sandwich_target(
                    comp,
                    w,
                    h,
                    &ws.comp_map,
                    &areas,
                    &labels,
                    area.saturating_mul(min_neighbor_ratio),
                )
                .is_some()
        })
        .count()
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
        let y = p / w;
        let x = p - y * w;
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
