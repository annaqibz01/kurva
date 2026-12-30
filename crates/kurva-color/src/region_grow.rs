//! Deterministic seeded watershed region growing outward from pure plateau cores.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use kurva_types::{Oklab, TRANSPARENT_INDEX};

use crate::colorspace::WorkingBuffer;
use crate::quantize_kmeans::nearest_index;

/// Priority-queue node ordered deterministically by lowest cost, then `(y, x, label)`.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct GrowNode {
    cost_bits: u32,
    y: u32,
    x: u32,
    label: u8,
}

impl Ord for GrowNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order turns Rust's max-heap into a min-heap.
        other
            .cost_bits
            .cmp(&self.cost_bits)
            .then_with(|| other.y.cmp(&self.y))
            .then_with(|| other.x.cmp(&self.x))
            .then_with(|| other.label.cmp(&self.label))
    }
}

impl PartialOrd for GrowNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Grow discrete palette labels outward from `core_mask` seeds using an edge-stopping watershed.
///
/// Each pixel is finalized at most once (`O(n log n)` bounded, CWE-835 compliant).
/// Edge transition pixels attach to their perceptually connected plateau rather than
/// spawning isolated halo islands.
pub fn grow_regions_watershed(
    buf: &WorkingBuffer,
    palette: &[Oklab],
    core_mask: &[bool],
) -> Vec<u8> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();
    let mut indices = vec![TRANSPARENT_INDEX; n];
    if palette.is_empty() || n == 0 {
        return indices;
    }

    let mut settled = vec![false; n];
    let mut heap = BinaryHeap::new();

    // Seed pure interior core pixels first.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if buf.alpha[idx] == 0 {
                settled[idx] = true;
                continue;
            }
            if core_mask[idx] {
                let lbl = nearest_index(buf.pixel_oklab(idx), palette) as u8;
                indices[idx] = lbl;
                settled[idx] = true;
            }
        }
    }

    // Push 4-neighbors of all settled core seeds into the priority heap.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !settled[idx] || indices[idx] == TRANSPARENT_INDEX {
                continue;
            }
            push_neighbors(
                idx,
                x,
                y,
                w,
                h,
                indices[idx],
                buf,
                palette,
                &settled,
                &mut heap,
            );
        }
    }

    while let Some(node) = heap.pop() {
        let x = node.x as usize;
        let y = node.y as usize;
        let idx = y * w + x;
        if settled[idx] {
            continue;
        }
        settled[idx] = true;
        indices[idx] = node.label;
        push_neighbors(
            idx, x, y, w, h, node.label, buf, palette, &settled, &mut heap,
        );
    }

    // Safety sweep: assign any unreachable opaque islands (e.g., completely isolated by alpha=0).
    for i in 0..n {
        if !settled[i] && buf.alpha[i] > 0 {
            indices[i] = nearest_index(buf.pixel_oklab(i), palette) as u8;
        }
    }

    indices
}

#[allow(clippy::too_many_arguments)]
fn push_neighbors(
    src_idx: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    label: u8,
    buf: &WorkingBuffer,
    palette: &[Oklab],
    settled: &[bool],
    heap: &mut BinaryHeap<GrowNode>,
) {
    let src_lab = buf.pixel_oklab(src_idx);
    let pal_lab = palette[label as usize];
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for (dx, dy) in dirs {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
            continue;
        }
        let nidx = ny as usize * w + nx as usize;
        if settled[nidx] || buf.alpha[nidx] == 0 {
            continue;
        }
        let dst_lab = buf.pixel_oklab(nidx);
        let cost = (dst_lab.dist(pal_lab) + 0.55 * dst_lab.dist(src_lab)).max(0.0);
        let cost_bits = if cost.is_finite() {
            cost.to_bits()
        } else {
            f32::MAX.to_bits()
        };
        heap.push(GrowNode {
            cost_bits,
            y: ny as u32,
            x: nx as u32,
            label,
        });
    }
}
