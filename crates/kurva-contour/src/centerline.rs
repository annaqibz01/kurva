//! Frame-field-guided skeletonization and centerline extraction for line-art sketches.

use crate::centerline_trace::trace_skeleton_to_graph;
use crate::error::ContourError;
use kurva_types::{ColorRgb, VectorGraph};

/// Extracts open stroke centerline chains from a binary `stroke_mask` (`!= 0` = ink)
/// using distance-transform half-width estimation, structure-tensor orientation field,
/// Zhang-Suen thinning, and frame-field X-junction branch pairing.
pub fn extract_centerline_vector_graph(
    stroke_mask: &[u8],
    width: usize,
    height: usize,
    ink_color: ColorRgb,
    bg_color: Option<ColorRgb>,
) -> Result<VectorGraph, ContourError> {
    if width == 0 || height == 0 {
        return Err(ContourError::EmptyCanvas);
    }
    let expected = width.saturating_mul(height);
    if stroke_mask.len() != expected {
        return Err(ContourError::InconsistentRaster {
            expected,
            actual: stroke_mask.len(),
        });
    }

    let mut skel: Vec<u8> = stroke_mask.iter().map(|&v| u8::from(v != 0)).collect();
    let half_widths = compute_half_widths(&skel, width, height);
    let tangents = compute_orientation_field(&half_widths, width, height);
    zhang_suen_thin(&mut skel, width, height);

    trace_skeleton_to_graph(
        &skel,
        &half_widths,
        &tangents,
        width,
        height,
        ink_color,
        bg_color,
    )
}

fn compute_half_widths(mask: &[u8], w: usize, h: usize) -> Vec<f64> {
    let inf = (w + h) as f64 * 2.0;
    let mut dist = vec![0.0_f64; w * h];
    for i in 0..mask.len() {
        if mask[i] != 0 {
            dist[i] = inf;
        }
    }
    let d1 = 1.0_f64;
    let d2 = std::f64::consts::SQRT_2;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if dist[i] == 0.0 {
                continue;
            }
            let mut m = dist[i];
            if x > 0 {
                m = m.min(dist[i - 1] + d1);
            }
            if y > 0 {
                m = m.min(dist[i - w] + d1);
                if x > 0 {
                    m = m.min(dist[i - w - 1] + d2);
                }
                if x + 1 < w {
                    m = m.min(dist[i - w + 1] + d2);
                }
            }
            dist[i] = m;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if dist[i] == 0.0 {
                continue;
            }
            let mut m = dist[i];
            if x + 1 < w {
                m = m.min(dist[i + 1] + d1);
            }
            if y + 1 < h {
                m = m.min(dist[i + w] + d1);
                if x + 1 < w {
                    m = m.min(dist[i + w + 1] + d2);
                }
                if x > 0 {
                    m = m.min(dist[i + w - 1] + d2);
                }
            }
            dist[i] = m;
        }
    }
    dist
}

fn compute_orientation_field(dist: &[f64], w: usize, h: usize) -> Vec<(f64, f64)> {
    let mut tangents = vec![(1.0_f64, 0.0_f64); w * h];
    if w < 3 || h < 3 {
        return tangents;
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut sxx = 0.0_f64;
            let mut syy = 0.0_f64;
            let mut sxy = 0.0_f64;
            for wy in -1_isize..=1 {
                for wx in -1_isize..=1 {
                    let cx = (x as isize + wx).clamp(1, w as isize - 2) as usize;
                    let cy = (y as isize + wy).clamp(1, h as isize - 2) as usize;
                    let idx = cy * w + cx;
                    let gx = dist[idx + 1] - dist[idx - 1];
                    let gy = dist[idx + w] - dist[idx - w];
                    sxx += gx * gx;
                    syy += gy * gy;
                    sxy += gx * gy;
                }
            }
            // Tangent is perpendicular to the principal gradient eigenvector.
            let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            let tx = -theta.sin();
            let ty = theta.cos();
            let len = (tx * tx + ty * ty).sqrt();
            if len > 1.0e-9 && tx.is_finite() && ty.is_finite() {
                tangents[y * w + x] = (tx / len, ty / len);
            }
        }
    }
    tangents
}

fn zhang_suen_thin(img: &mut [u8], w: usize, h: usize) {
    if w < 3 || h < 3 {
        return;
    }
    let max_iters = w.max(h);
    let mut to_clear = Vec::new();
    for _ in 0..max_iters {
        let mut changed = false;
        for step in 0..2 {
            to_clear.clear();
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let idx = y * w + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[(y - 1) * w + x];
                    let p3 = img[(y - 1) * w + x + 1];
                    let p4 = img[y * w + x + 1];
                    let p5 = img[(y + 1) * w + x + 1];
                    let p6 = img[(y + 1) * w + x];
                    let p7 = img[(y + 1) * w + x - 1];
                    let p8 = img[y * w + x - 1];
                    let p9 = img[(y - 1) * w + x - 1];
                    let n = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&n) {
                        continue;
                    }
                    let seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let transitions = seq.windows(2).filter(|s| s[0] == 0 && s[1] == 1).count();
                    if transitions != 1 {
                        continue;
                    }
                    let ok = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if ok {
                        to_clear.push(idx);
                    }
                }
            }
            if !to_clear.is_empty() {
                changed = true;
                for &idx in &to_clear {
                    img[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
}
