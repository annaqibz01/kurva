//! Deterministic `O(n)` hierarchical bucket-queue watershed region growing in sRGB.

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

use crate::colorspace::{srgb_dist_sq, WorkingBuffer};

const NUM_BUCKETS: usize = 1024;

/// Fixed-bucket FIFO priority queue delivering `O(1)` amortized push/pop for integer edge costs.
struct BucketQueue {
    buckets: Vec<Vec<(u32, u8)>>,
    heads: Vec<usize>,
    cursor: usize,
    len: usize,
}

impl BucketQueue {
    fn new() -> Self {
        Self {
            buckets: (0..NUM_BUCKETS).map(|_| Vec::new()).collect(),
            heads: vec![0; NUM_BUCKETS],
            cursor: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, cost: usize, idx: u32, label: u8) {
        let b = cost.min(NUM_BUCKETS - 1);
        self.buckets[b].push((idx, label));
        if b < self.cursor {
            self.cursor = b;
        }
        self.len += 1;
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<(u32, u8)> {
        if self.len == 0 {
            return None;
        }
        while self.cursor < NUM_BUCKETS {
            let head = self.heads[self.cursor];
            let bucket = &self.buckets[self.cursor];
            if head < bucket.len() {
                let item = bucket[head];
                self.heads[self.cursor] = head + 1;
                self.len -= 1;
                return Some(item);
            }
            self.cursor += 1;
        }
        None
    }
}

/// Grow discrete palette labels outward from `core_mask` seeds using an `O(n)` bucket-queue
/// watershed in straight sRGB (zero Oklab conversions, zero heap rebalancing).
pub fn grow_regions_watershed(
    buf: &WorkingBuffer,
    palette_rgb: &[ColorRgb],
    core_mask: &[bool],
) -> Vec<u8> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();
    let mut indices = vec![TRANSPARENT_INDEX; n];
    if palette_rgb.is_empty() || n == 0 {
        return indices;
    }

    let pal: Vec<[u8; 3]> = palette_rgb.iter().map(|c| [c.r, c.g, c.b]).collect();
    let mut settled = vec![false; n];
    let mut queue = BucketQueue::new();

    // Seed pure interior core pixels in row-major order with a 1-entry last-color cache.
    let mut prev_rgb = [0u8; 3];
    let mut prev_lbl = 0u8;
    let mut has_prev = false;
    let srgb = &buf.srgb;
    let alpha = &buf.alpha;
    for i in 0..n {
        if alpha[i] == 0 {
            settled[i] = true;
            continue;
        }
        if core_mask[i] {
            let rgb = srgb[i];
            let lbl = if has_prev && rgb == prev_rgb {
                prev_lbl
            } else {
                let l = nearest_srgb_index(rgb, &pal) as u8;
                prev_rgb = rgb;
                prev_lbl = l;
                has_prev = true;
                l
            };
            indices[i] = lbl;
            settled[i] = true;
        }
    }

    // Push 4-neighbors of settled frontier pixels only (skip interior fully-settled pixels).
    for y in 0..h {
        let row = y * w;
        if y > 0 && y + 1 < h {
            for x in 1..(w - 1) {
                let idx = row + x;
                if !settled[idx] || indices[idx] == TRANSPARENT_INDEX {
                    continue;
                }
                if settled[idx - 1] && settled[idx + 1] && settled[idx - w] && settled[idx + w] {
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
                    &pal,
                    &settled,
                    &mut queue,
                );
            }
            for x in [0usize, w - 1] {
                let idx = row + x;
                if settled[idx] && indices[idx] != TRANSPARENT_INDEX {
                    push_neighbors(
                        idx,
                        x,
                        y,
                        w,
                        h,
                        indices[idx],
                        buf,
                        &pal,
                        &settled,
                        &mut queue,
                    );
                }
            }
        } else {
            for x in 0..w {
                let idx = row + x;
                if settled[idx] && indices[idx] != TRANSPARENT_INDEX {
                    push_neighbors(
                        idx,
                        x,
                        y,
                        w,
                        h,
                        indices[idx],
                        buf,
                        &pal,
                        &settled,
                        &mut queue,
                    );
                }
            }
        }
    }

    while let Some((idx_u32, label)) = queue.pop() {
        let idx = idx_u32 as usize;
        if settled[idx] {
            continue;
        }
        settled[idx] = true;
        indices[idx] = label;
        let y = idx / w;
        let x = idx - y * w;
        push_neighbors(idx, x, y, w, h, label, buf, &pal, &settled, &mut queue);
    }

    // Safety sweep: assign any unreachable opaque islands (e.g. completely isolated by alpha=0).
    for i in 0..n {
        if !settled[i] && alpha[i] > 0 {
            indices[i] = nearest_srgb_index(srgb[i], &pal) as u8;
        }
    }

    indices
}

#[inline]
pub fn nearest_srgb_index(rgb: [u8; 3], palette: &[[u8; 3]]) -> usize {
    let mut best_idx = 0usize;
    let mut best_d = u32::MAX;
    for (idx, &p) in palette.iter().enumerate() {
        let d = srgb_dist_sq(rgb, p);
        if d < best_d {
            best_d = d;
            best_idx = idx;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_neighbors(
    src_idx: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    label: u8,
    buf: &WorkingBuffer,
    pal: &[[u8; 3]],
    settled: &[bool],
    queue: &mut BucketQueue,
) {
    let src_rgb = buf.srgb[src_idx];
    let pal_rgb = pal[label as usize];

    if x > 0 {
        maybe_push(src_idx - 1, src_rgb, pal_rgb, label, buf, settled, queue);
    }
    if x + 1 < w {
        maybe_push(src_idx + 1, src_rgb, pal_rgb, label, buf, settled, queue);
    }
    if y > 0 {
        maybe_push(src_idx - w, src_rgb, pal_rgb, label, buf, settled, queue);
    }
    if y + 1 < h {
        maybe_push(src_idx + w, src_rgb, pal_rgb, label, buf, settled, queue);
    }
}

#[inline(always)]
fn maybe_push(
    nidx: usize,
    src_rgb: [u8; 3],
    pal_rgb: [u8; 3],
    label: u8,
    buf: &WorkingBuffer,
    settled: &[bool],
    queue: &mut BucketQueue,
) {
    if settled[nidx] || buf.alpha[nidx] == 0 {
        return;
    }
    let dst_rgb = buf.srgb[nidx];
    let d_pal = (srgb_dist_sq(dst_rgb, pal_rgb) as f32).sqrt();
    let d_grad = (srgb_dist_sq(dst_rgb, src_rgb) as f32).sqrt();
    let cost = ((d_pal + 0.55 * d_grad) * 1.45) as usize;
    queue.push(cost, nidx as u32, label);
}
