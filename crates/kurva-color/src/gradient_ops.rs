//! Low-level Sobel gradient and linear anti-aliasing ramp kernels in Oklab space.

use crate::region::dist_sq_oklab;
use crate::stroke::{at_clamped, opposing_pairs};

/// Base Oklab gradient magnitude threshold separating flat interiors from edges.
pub(crate) const BASE_GRAD_THRESHOLD: f32 = 0.055;

/// Secondary magnitude threshold for wide 2-3 px anti-aliased transition fringes.
const WIDE_RAMP_GRAD_THRESHOLD: f32 = 0.024;

#[inline]
pub(crate) fn sobel_from_taps(t: &[[f32; 3]; 8]) -> (f32, [f32; 2]) {
    let (mut gx, mut gy) = ([0.0_f32; 3], [0.0_f32; 3]);
    let (mut grad_sq, mut best_c, mut best_c_sq) = (0.0_f32, 0_usize, -1.0_f32);
    for c in 0..3 {
        let cx = (t[2][c] + 2.0 * t[4][c] + t[7][c] - t[0][c] - 2.0 * t[3][c] - t[5][c]) * 0.25;
        let cy = (t[5][c] + 2.0 * t[6][c] + t[7][c] - t[0][c] - 2.0 * t[1][c] - t[2][c]) * 0.25;
        gx[c] = cx;
        gy[c] = cy;
        let c_sq = cx * cx + cy * cy;
        grad_sq += c_sq;
        if c_sq > best_c_sq {
            best_c_sq = c_sq;
            best_c = c;
        }
    }
    let (rx, ry) = (gx[best_c], gy[best_c]);
    let (mut sx, mut sy) = (0.0_f32, 0.0_f32);
    for c in 0..3 {
        let s = if gx[c] * rx + gy[c] * ry >= 0.0 {
            1.0
        } else {
            -1.0
        };
        sx += s * gx[c];
        sy += s * gy[c];
    }
    let norm = (sx * sx + sy * sy).sqrt();
    let normal = if norm > 1e-6 {
        [sx / norm, sy / norm]
    } else {
        [0.0, 0.0]
    };
    (grad_sq.sqrt(), normal)
}

/// Computes normalized 3x3 Sobel gradient magnitude and unit edge normal in Oklab space.
pub(crate) fn sobel(lab: &[[f32; 3]], x: isize, y: isize, w: usize, h: usize) -> (f32, [f32; 2]) {
    sobel_from_taps(&[
        at_clamped(lab, x - 1, y - 1, w, h),
        at_clamped(lab, x, y - 1, w, h),
        at_clamped(lab, x + 1, y - 1, w, h),
        at_clamped(lab, x - 1, y, w, h),
        at_clamped(lab, x + 1, y, w, h),
        at_clamped(lab, x - 1, y + 1, w, h),
        at_clamped(lab, x, y + 1, w, h),
        at_clamped(lab, x + 1, y + 1, w, h),
    ])
}

#[inline]
fn ramp_dot_neg(c: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> bool {
    (p1[0] - c[0]) * (p2[0] - c[0])
        + (p1[1] - c[1]) * (p2[1] - c[1])
        + (p1[2] - c[2]) * (p2[2] - c[2])
        < -1e-5
}

#[inline]
fn ramp_collinear(c: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> bool {
    let ab = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if ab_sq < 0.008 {
        return false;
    }
    let ac = [c[0] - p1[0], c[1] - p1[1], c[2] - p1[2]];
    let proj = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_sq;
    if !(0.04..=0.96).contains(&proj) {
        return false;
    }
    let perp = [
        p1[0] + proj * ab[0],
        p1[1] + proj * ab[1],
        p1[2] + proj * ab[2],
    ];
    dist_sq_oklab(c, perp) <= 0.12 * ab_sq
}

/// Returns `true` if `center` lies monotonically between opposing neighbors at 1-px or 2-px reach.
pub(crate) fn is_aa_ramp(
    lab: &[[f32; 3]],
    x: isize,
    y: isize,
    w: usize,
    h: usize,
    normal: [f32; 2],
    mag: f32,
) -> bool {
    if x >= 2 && y >= 2 && (x as usize) + 2 < w && (y as usize) + 2 < h {
        return is_aa_ramp_interior(lab, y as usize * w + x as usize, w, normal, mag);
    }
    let c = at_clamped(lab, x, y, w, h);
    if mag > BASE_GRAD_THRESHOLD
        && opposing_pairs(lab, x, y, w, h)
            .into_iter()
            .any(|(p1, p2)| ramp_dot_neg(c, p1, p2))
    {
        return true;
    }
    if mag > WIDE_RAMP_GRAD_THRESHOLD && (normal[0] * normal[0] + normal[1] * normal[1]) > 0.25 {
        for (sn, sp) in [(1.0_f32, 2.0_f32), (2.0, 1.0), (2.0, 2.0)] {
            let p1 = at_clamped(
                lab,
                (x as f32 - sn * normal[0]).round() as isize,
                (y as f32 - sn * normal[1]).round() as isize,
                w,
                h,
            );
            let p2 = at_clamped(
                lab,
                (x as f32 + sp * normal[0]).round() as isize,
                (y as f32 + sp * normal[1]).round() as isize,
                w,
                h,
            );
            if ramp_collinear(c, p1, p2) {
                return true;
            }
        }
    }
    false
}

#[inline]
pub(crate) fn is_aa_ramp_interior(
    lab: &[[f32; 3]],
    idx: usize,
    w: usize,
    normal: [f32; 2],
    mag: f32,
) -> bool {
    let c = lab[idx];
    if mag > BASE_GRAD_THRESHOLD
        && (ramp_dot_neg(c, lab[idx - 1], lab[idx + 1])
            || ramp_dot_neg(c, lab[idx - w], lab[idx + w])
            || ramp_dot_neg(c, lab[idx - w - 1], lab[idx + w + 1])
            || ramp_dot_neg(c, lab[idx - w + 1], lab[idx + w - 1]))
    {
        return true;
    }
    if mag > WIDE_RAMP_GRAD_THRESHOLD && (normal[0] * normal[0] + normal[1] * normal[1]) > 0.25 {
        let base = idx as isize;
        let wi = w as isize;
        for (sn, sp) in [(1.0_f32, 2.0_f32), (2.0, 1.0), (2.0, 2.0)] {
            let p1 = lab[(base
                + (-sn * normal[1]).round() as isize * wi
                + (-sn * normal[0]).round() as isize) as usize];
            let p2 = lab[(base
                + (sp * normal[1]).round() as isize * wi
                + (sp * normal[0]).round() as isize) as usize];
            if ramp_collinear(c, p1, p2) {
                return true;
            }
        }
    }
    false
}
