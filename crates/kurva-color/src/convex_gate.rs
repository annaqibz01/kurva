//! Linear sRGB pairwise convexity gate eliminating 3rd-party boundary confetti on AA edges.
//!
//! Uses a boundary-only active list and sparse change log so interior pixels are skipped
//! with bit-identical results.

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

use crate::colorspace::{srgb_lut, srgb_to_linear_rgb, WorkingBuffer};

/// Enforce pairwise convexity along label boundaries (`O(perimeter)` per pass, max 2 passes).
///
/// Whenever a boundary pixel lies close to the linear-light blend segment `A + t*(B - A)`
/// between its two dominant neighboring labels `(A, B)`, third-party label intrusion `C` is
/// forbidden and the pixel snaps to the closer endpoint (`A` for `t <= 0.5`, else `B`).
pub fn apply_convex_gate(
    buf: &WorkingBuffer,
    palette_rgb: &[ColorRgb],
    indices: &mut [u8],
    stroke_mask: &[bool],
    max_linear_residual: f32,
) -> usize {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 || palette_rgb.len() <= 2 {
        return 0;
    }

    let lut = srgb_lut();
    let palette_lin: Vec<[f32; 3]> = palette_rgb.iter().map(|&c| srgb_to_linear_rgb(c)).collect();

    // Pass 0: discover boundary pixels once with fast interior skip (no full-image clone).
    let mut active = Vec::new();
    for y in 0..h {
        let row = y * w;
        if y > 0 && y + 1 < h {
            let prev = &indices[row - w..row];
            let curr = &indices[row..row + w];
            let next = &indices[row + w..row + 2 * w];
            for x in 1..(w - 1) {
                let c = curr[x];
                if c == TRANSPARENT_INDEX {
                    continue;
                }
                if curr[x - 1] == c
                    && curr[x + 1] == c
                    && prev[x] == c
                    && next[x] == c
                    && prev[x - 1] == c
                    && prev[x + 1] == c
                    && next[x - 1] == c
                    && next[x + 1] == c
                {
                    continue;
                }
                if !stroke_mask[row + x] {
                    active.push(row + x);
                }
            }
            // Left and right border columns for interior rows.
            for x in [0usize, w - 1] {
                let idx = row + x;
                if curr[x] != TRANSPARENT_INDEX && !stroke_mask[idx] {
                    active.push(idx);
                }
            }
        } else {
            for x in 0..w {
                let idx = row + x;
                if indices[idx] != TRANSPARENT_INDEX && !stroke_mask[idx] {
                    active.push(idx);
                }
            }
        }
    }

    if active.is_empty() {
        return 0;
    }

    let mut total_snapped = 0usize;
    let mut changes: Vec<(usize, u8)> = Vec::new();
    let mut extra: Vec<usize> = Vec::new();

    for pass in 0..2 {
        changes.clear();
        for &idx in &active {
            let cur = indices[idx];
            if cur == TRANSPARENT_INDEX {
                continue;
            }
            let y = idx / w;
            let x = idx - y * w;
            let Some((a, b)) = top_two_neighbor_labels(x, y, w, h, indices, cur) else {
                continue;
            };
            if cur == a || cur == b {
                continue;
            }
            let [r8, g8, b8] = buf.srgb[idx];
            let p = [lut[r8 as usize], lut[g8 as usize], lut[b8 as usize]];
            let (t, res) = project_segment(p, palette_lin[a as usize], palette_lin[b as usize]);
            if res.is_finite() && res <= max_linear_residual {
                changes.push((idx, if t <= 0.5 { a } else { b }));
            }
        }
        if changes.is_empty() {
            break;
        }
        for &(idx, new_lbl) in &changes {
            indices[idx] = new_lbl;
        }
        total_snapped += changes.len();
        if pass == 0 {
            extra.clear();
            for &(idx, _) in &changes {
                let y = idx / w;
                let x = idx - y * w;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if indices[nidx] != TRANSPARENT_INDEX && !stroke_mask[nidx] {
                            extra.push(nidx);
                        }
                    }
                }
            }
            active.extend_from_slice(&extra);
            active.sort_unstable();
            active.dedup();
        }
    }

    total_snapped
}

/// Return the two most frequent neighboring labels differing from `self_label`.
fn top_two_neighbor_labels(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    indices: &[u8],
    self_label: u8,
) -> Option<(u8, u8)> {
    let mut counts: [(u8, u8); 8] = [(0, 0); 8];
    let mut len = 0usize;

    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);

    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            if nx == x && ny == y {
                continue;
            }
            let nl = indices[row + nx];
            if nl == TRANSPARENT_INDEX || nl == self_label {
                continue;
            }
            if let Some(slot) = counts[..len].iter_mut().find(|(lbl, _)| *lbl == nl) {
                slot.1 += 1;
            } else if len < 8 {
                counts[len] = (nl, 1);
                len += 1;
            }
        }
    }

    if len < 2 {
        return None;
    }

    counts[..len].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Some((counts[0].0, counts[1].0))
}

#[inline]
fn project_segment(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if denom < 1e-8 {
        return (0.0, f32::INFINITY);
    }
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + ab[0] * t);
    let dy = p[1] - (a[1] + ab[1] * t);
    let dz = p[2] - (a[2] + ab[2] * t);
    (t, (dx * dx + dy * dy + dz * dz).sqrt())
}
