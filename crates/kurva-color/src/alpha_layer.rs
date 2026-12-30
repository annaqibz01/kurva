//! Separation of translucent drop shadows from opaque vector regions and 1-px AA alpha edges.

use std::borrow::Cow;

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
    /// `true` when at least one standalone translucent shadow pixel exists.
    pub has_translucent: bool,
    /// `true` when at least one 1-px AA border pixel exists.
    pub has_aa_border: bool,
}

/// Classify semi-transparent pixels into pure translucent shadow regions vs 1-px AA borders.
pub fn separate_translucent_pixels(
    _rgba: &image::RgbaImage,
    buf: &WorkingBuffer,
) -> TranslucentSeparation {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();

    // Fast path: most JPEGs and opaque assets have zero semi-transparent pixels.
    let mut any_semi = false;
    for &a in &buf.alpha {
        if a > 0 && a < OPAQUE_ALPHA_THRESHOLD {
            any_semi = true;
            break;
        }
    }
    if !any_semi {
        return TranslucentSeparation {
            translucent_mask: Vec::new(),
            translucent_rgb: Vec::new(),
            aa_border_mask: Vec::new(),
            has_translucent: false,
            has_aa_border: false,
        };
    }

    let mut aa_border_mask = vec![false; n];
    let mut translucent_mask = vec![false; n];
    let mut translucent_rgb = vec![ColorRgb::default(); n];
    let mut has_translucent = false;
    let mut has_aa_border = false;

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
                has_aa_border = true;
            } else {
                translucent_mask[idx] = true;
                let [r, g, b] = buf.srgb[idx];
                translucent_rgb[idx] = ColorRgb::new(r, g, b);
                has_translucent = true;
            }
        }
    }

    if !has_translucent {
        translucent_mask = Vec::new();
        translucent_rgb = Vec::new();
    }
    if !has_aa_border {
        aa_border_mask = Vec::new();
    }

    TranslucentSeparation {
        translucent_mask,
        translucent_rgb,
        aa_border_mask,
        has_translucent,
        has_aa_border,
    }
}

/// Zero-copy borrow when the image has no translucent shadows or AA borders; otherwise clones
/// and zeroes alpha on masked pixels so opaque quantization ignores soft drop shadows.
pub fn build_opaque_working_buffer<'a>(
    buf: &'a WorkingBuffer,
    sep: &TranslucentSeparation,
) -> Cow<'a, WorkingBuffer> {
    if !sep.has_translucent && !sep.has_aa_border {
        return Cow::Borrowed(buf);
    }
    let mut out = buf.clone();
    if sep.has_translucent {
        for (i, &is_trans) in sep.translucent_mask.iter().enumerate() {
            if is_trans {
                out.alpha[i] = 0;
            }
        }
    }
    if sep.has_aa_border {
        for (i, &is_aa) in sep.aa_border_mask.iter().enumerate() {
            if is_aa {
                out.alpha[i] = 0;
            }
        }
    }
    Cow::Owned(out)
}

/// Snap 1-px AA alpha border pixels to their strongest adjacent opaque label, and ensure
/// every translucent shadow pixel holds `TRANSPARENT_INDEX` in `indices`.
pub fn finalize_translucent_labels(
    width: u32,
    height: u32,
    indices: &mut [u8],
    sep: &TranslucentSeparation,
) {
    if !sep.has_aa_border && !sep.has_translucent {
        return;
    }

    let w = width as usize;
    let h = height as usize;

    if sep.has_aa_border {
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
