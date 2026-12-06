//! Linear-light analytical rasterizer using Green's Theorem pixel coverage.

use kurva_types::{ColorRgb, VectorPath};

use crate::green_area::{cell_coverage, flatten_vector_path, LineSeg, DEFAULT_FLATNESS_TOL};
use crate::{EvalError, RgbaImage};

/// Converts an sRGB channel `[0..255]` to linear light `[0.0..1.0]`.
pub fn srgb_to_linear(c: u8) -> f64 {
    let s = c as f64 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear-light channel `[0.0..1.0]` back to sRGB `[0..255]`.
pub fn linear_to_srgb(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn path_bounds(
    segs: &[LineSeg],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    if segs.is_empty() || width == 0 || height == 0 {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(a, b) in segs {
        min_x = min_x.min(a.x).min(b.x);
        min_y = min_y.min(a.y).min(b.y);
        max_x = max_x.max(a.x).max(b.x);
        max_y = max_y.max(a.y).max(b.y);
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let x0 = (min_x.floor().max(0.0) as usize).min(width);
    let y0 = (min_y.floor().max(0.0) as usize).min(height);
    let x1 = (max_x.ceil().max(0.0) as usize).min(width);
    let y1 = (max_y.ceil().max(0.0) as usize).min(height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

/// Rasterizes `&[VectorPath]` and `&[ColorRgb]` at `(width, height)` in linear light.
///
/// Evaluates narrow-band bounding-box cells per path using closed-form Green's Theorem
/// coverage and composites layers over `bg` in linear light.
pub fn rasterize_paths(
    paths: &[VectorPath],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    bg: [u8; 4],
) -> Result<RgbaImage, EvalError> {
    let pixel_count = width
        .checked_mul(height)
        .ok_or(EvalError::InvalidImageBuffer {
            width,
            height,
            actual: 0,
        })?;
    let bg_a = bg[3] as f64 / 255.0;
    let bg_lin = [
        srgb_to_linear(bg[0]) * bg_a,
        srgb_to_linear(bg[1]) * bg_a,
        srgb_to_linear(bg[2]) * bg_a,
        bg_a,
    ];
    let mut buf = vec![bg_lin; pixel_count];

    for path in paths {
        let Some(&color) = palette.get(path.color_id as usize) else {
            continue;
        };
        let segs = flatten_vector_path(path, DEFAULT_FLATNESS_TOL)?;
        let Some((x0, y0, x1, y1)) = path_bounds(&segs, width, height) else {
            continue;
        };
        let src_r = srgb_to_linear(color.r);
        let src_g = srgb_to_linear(color.g);
        let src_b = srgb_to_linear(color.b);

        let num_rows = y1 - y0;
        let mut row_buckets: Vec<Vec<LineSeg>> = vec![Vec::new(); num_rows];
        for &seg in &segs {
            let sy0 = seg.0.y.min(seg.1.y);
            let sy1 = seg.0.y.max(seg.1.y);
            if (seg.0.y - seg.1.y).abs() < 1.0e-15 {
                continue;
            }
            let r0 = (sy0.floor().max(y0 as f64) as usize).clamp(y0, y1);
            let r1 = (sy1.ceil().min(y1 as f64) as usize).clamp(y0, y1);
            for py in r0..r1 {
                row_buckets[py - y0].push(seg);
            }
        }

        for (dy, row_segs) in row_buckets.iter().enumerate() {
            if row_segs.is_empty() {
                continue;
            }
            let py = y0 + dy;
            let row_offset = py * width;
            for px in x0..x1 {
                let cov = cell_coverage(row_segs, px, py);
                if cov <= 1.0e-9 {
                    continue;
                }
                let inv = 1.0 - cov;
                let cell = &mut buf[row_offset + px];
                cell[0] = src_r * cov + cell[0] * inv;
                cell[1] = src_g * cov + cell[1] * inv;
                cell[2] = src_b * cov + cell[2] * inv;
                cell[3] = cov + cell[3] * inv;
            }
        }
    }

    let mut out = Vec::with_capacity(pixel_count * 4);
    for px in buf {
        let a = px[3].clamp(0.0, 1.0);
        if a <= 1.0e-9 {
            out.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            out.push(linear_to_srgb(px[0] / a));
            out.push(linear_to_srgb(px[1] / a));
            out.push(linear_to_srgb(px[2] / a));
            out.push((a * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    RgbaImage::from_raw(width, height, out)
}
