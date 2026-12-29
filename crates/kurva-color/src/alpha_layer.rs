//! Separation of translucent drop shadows from opaque vector regions and 1-px AA alpha edges.

use kurva_types::{ColorRgb, TRANSPARENT_INDEX};

use crate::colorspace::WorkingBuffer;

/// Alpha threshold separating opaque vector fills (`>= 235`) from translucent pixels (`1..235`).
pub const OPAQUE_ALPHA_THRESHOLD: u8 = 235;

/// Result of classifying semi-transparent pixels into soft shadow layers vs 1-px AA borders.
#[derive(Debug, Clone)]
pub struct TranslucentSeparation {
    /// Empty when no translucent shadow pixels exist; otherwise row-major mask (`true` = shadow).
    pub translucent_mask: Vec<bool>,
    /// Empty when no translucent shadow pixels exist; otherwise straight sRGB color per pixel.
    pub translucent_rgb: Vec<ColorRgb>,
    /// Row-major mask marking 1-px AA edge pixels (`1 <= alpha < 235` touching opaque pixels).
    pub aa_border_mask: Vec<bool>,
    /// Working buffer copy with translucent shadow pixels masked to `alpha = 0` for opaque
    /// palette quantization and contour-ready labeling.
    pub has_translucent: bool,
}

/// Classify semi-transparent pixels into pure translucent shadow regions vs 1-px AA borders.
///
/// Pixels with `1 <= alpha < 235` that touch an opaque pixel (`alpha >= 235`) are treated as
/// anti-aliased edges belonging to the adjacent opaque region rather than standalone shadows.
/// All other `1 <= alpha < 235` pixels are isolated in `translucent_mask` / `translucent_rgb`.
pub fn separate_translucent_pixels(
    rgba: &image::RgbaImage,
    buf: &WorkingBuffer,
) -> TranslucentSeparation {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();

    let mut aa_border_mask = vec![false; n];
    let mut translucent_mask = vec![false; n];
    let mut translucent_rgb = vec![ColorRgb::default(); n];
    let mut has_translucent = false;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = buf.alpha[idx];
            if a == 0 || a >= OPAQUE_ALPHA_THRESHOLD {
                continue;
            }
            if touches_opaque_4n(x, y, w, h, &buf.alpha) {
                aa_border_mask[idx] = true;
            } else {
                translucent_mask[idx] = true;
                let px = rgba.get_pixel(x as u32, y as u32).0;
                translucent_rgb[idx] = ColorRgb::new(px[0], px[1], px[2]);
                has_translucent = true;
            }
        }
    }

    if !has_translucent {
        return TranslucentSeparation {
            translucent_mask: Vec::new(),
            translucent_rgb: Vec::new(),
            aa_border_mask,
            has_translucent: false,
        };
    }

    TranslucentSeparation {
        translucent_mask,
        translucent_rgb,
        aa_border_mask,
        has_translucent: true,
    }
}

/// Zero out alpha on translucent shadow pixels inside a cloned `WorkingBuffer` so opaque
/// quantization, plateau seeding, and region growing ignore soft drop shadows completely.
pub fn build_opaque_working_buffer(
    buf: &WorkingBuffer,
    sep: &TranslucentSeparation,
) -> WorkingBuffer {
    if !sep.has_translucent {
        return buf.clone();
    }
    let mut out = buf.clone();
    for (i, &is_trans) in sep.translucent_mask.iter().enumerate() {
        if is_trans || sep.aa_border_mask[i] {
            out.alpha[i] = 0;
        }
    }
    out
}

/// Snap 1-px AA alpha border pixels to their strongest adjacent opaque label, and ensure
/// every translucent shadow pixel holds `TRANSPARENT_INDEX` in `indices`.
pub fn finalize_translucent_labels(
    width: u32,
    height: u32,
    indices: &mut [u8],
    sep: &TranslucentSeparation,
) {
    let w = width as usize;
    let h = height as usize;

    // Assign 1-px AA border pixels from their opaque 8-neighbors (prevents yellow/foreign slivers).
    let src = indices.to_vec();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !sep.aa_border_mask[idx] {
                continue;
            }
            if let Some(nb) = dominant_opaque_neighbor(x, y, w, h, &src) {
                indices[idx] = nb;
            } else {
                indices[idx] = TRANSPARENT_INDEX;
            }
        }
    }

    if sep.has_translucent {
        for (i, &is_trans) in sep.translucent_mask.iter().enumerate() {
            if is_trans {
                indices[i] = TRANSPARENT_INDEX;
            }
        }
    }
}

#[inline]
fn touches_opaque_4n(x: usize, y: usize, w: usize, h: usize, alpha: &[u8]) -> bool {
    let idx = y * w + x;
    (x > 0 && alpha[idx - 1] >= OPAQUE_ALPHA_THRESHOLD)
        || (x + 1 < w && alpha[idx + 1] >= OPAQUE_ALPHA_THRESHOLD)
        || (y > 0 && alpha[idx - w] >= OPAQUE_ALPHA_THRESHOLD)
        || (y + 1 < h && alpha[idx + w] >= OPAQUE_ALPHA_THRESHOLD)
}

fn dominant_opaque_neighbor(x: usize, y: usize, w: usize, h: usize, indices: &[u8]) -> Option<u8> {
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
            let lbl = indices[row + nx];
            if lbl == TRANSPARENT_INDEX {
                continue;
            }
            if let Some(slot) = counts[..len].iter_mut().find(|(l, _)| *l == lbl) {
                slot.1 += 1;
            } else if len < 8 {
                counts[len] = (lbl, 1);
                len += 1;
            }
        }
    }

    counts[..len]
        .iter()
        .copied()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(lbl, _)| lbl)
}
