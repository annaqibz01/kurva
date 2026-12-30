//! Linear sRGB pairwise convexity gate eliminating 3rd-party boundary confetti on AA edges.

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

use crate::colorspace::{srgb_to_linear_rgb, WorkingBuffer};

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

    let palette_lin: Vec<[f32; 3]> = palette_rgb.iter().map(|&c| srgb_to_linear_rgb(c)).collect();
    let mut total_snapped = 0usize;
    let mut next = indices.to_vec();

    for _ in 0..2 {
        let mut snapped = 0usize;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let cur = indices[idx];
                if cur == TRANSPARENT_INDEX || stroke_mask[idx] {
                    next[idx] = cur;
                    continue;
                }
                let Some((a, b)) = top_two_neighbor_labels(x, y, w, h, indices, cur) else {
                    next[idx] = cur;
                    continue;
                };
                if cur == a || cur == b {
                    next[idx] = cur;
                    continue;
                }
                let p = buf.pixel_linear(idx);
                let (t, res) = project_segment(p, palette_lin[a as usize], palette_lin[b as usize]);
                if res.is_finite() && res <= max_linear_residual {
                    next[idx] = if t <= 0.5 { a } else { b };
                    snapped += 1;
                } else {
                    next[idx] = cur;
                }
            }
        }
        indices.copy_from_slice(&next);
        total_snapped += snapped;
        if snapped == 0 {
            break;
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
    let rx = a[0] + t * ab[0] - p[0];
    let ry = a[1] + t * ab[1] - p[1];
    let rz = a[2] + t * ab[2] - p[2];
    (t, (rx * rx + ry * ry + rz * rz).sqrt())
}
