//! O(N) luminance-guided Oklab chroma filter and interior-pixel palette re-estimation.

use crate::alpha::{AlphaMap, AlphaState, TRANSPARENT_INDEX};
use crate::gradient::PixelKind;
use crate::oklab;
use crate::palette::PaletteModel;

/// Default regularization epsilon for Oklab luminance guidance (`L in [0, 1]`).
pub const DEFAULT_GUIDED_EPS: f64 = 0.002;
const MIN_INTERIOR_PIXELS: usize = 8;

#[inline]
fn box_sum(sat: &[f64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    sat[y1 * stride + x1] - sat[y0 * stride + x1] - sat[y1 * stride + x0] + sat[y0 * stride + x0]
}

fn build_sat(values: &[f64], width: usize, height: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut sat = vec![0.0_f64; stride * (height + 1)];
    for y in 0..height {
        let mut row_acc = 0.0_f64;
        let (in_row, prev_row, cur_row) = (y * width, y * stride, (y + 1) * stride);
        for x in 0..width {
            row_acc += values[in_row + x];
            sat[cur_row + x + 1] = sat[prev_row + x + 1] + row_acc;
        }
    }
    sat
}

#[inline]
fn linear_coeffs(mean_i: f64, var_i: f64, mean_p: f64, mean_ip: f64, eps: f64) -> (f64, f64) {
    if var_i <= 0.0 {
        return (0.0, mean_p);
    }
    let a = (mean_ip - mean_i * mean_p) / (var_i + eps);
    if !a.is_finite() {
        return (0.0, mean_p);
    }
    let b = mean_p - a * mean_i;
    if !b.is_finite() {
        (0.0, mean_p)
    } else {
        (a, b)
    }
}

/// Applies an O(N) He-Sun-Tang guided filter to Oklab chroma channels `(a, b)`
/// using the luminance channel `L` as the edge-preserving guidance image.
pub fn guided_chroma_filter(
    lab: &[[f32; 3]],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
    radius: usize,
    eps: f64,
) -> Vec<[f32; 3]> {
    let total = width * height;
    if total == 0 || lab.len() != total || radius == 0 {
        return lab.to_vec();
    }
    let eps = if eps.is_finite() && eps > 0.0 {
        eps
    } else {
        DEFAULT_GUIDED_EPS
    };
    let (mut m, mut i_b, mut ii_b) = (vec![0.0; total], vec![0.0; total], vec![0.0; total]);
    let (mut a_b, mut ia_b, mut b_b, mut ib_b) = (
        vec![0.0; total],
        vec![0.0; total],
        vec![0.0; total],
        vec![0.0; total],
    );
    for idx in 0..total {
        if alpha.states[idx] == AlphaState::Transparent {
            continue;
        }
        let (l, a, b) = (
            f64::from(lab[idx][0]),
            f64::from(lab[idx][1]),
            f64::from(lab[idx][2]),
        );
        if l.is_finite() && a.is_finite() && b.is_finite() {
            m[idx] = 1.0;
            i_b[idx] = l;
            ii_b[idx] = l * l;
            a_b[idx] = a;
            ia_b[idx] = l * a;
            b_b[idx] = b;
            ib_b[idx] = l * b;
        }
    }
    let (sat_m, sat_i, sat_ii) = (
        build_sat(&m, width, height),
        build_sat(&i_b, width, height),
        build_sat(&ii_b, width, height),
    );
    let (sat_a, sat_ia) = (
        build_sat(&a_b, width, height),
        build_sat(&ia_b, width, height),
    );
    let (sat_b, sat_ib) = (
        build_sat(&b_b, width, height),
        build_sat(&ib_b, width, height),
    );
    let stride = width + 1;
    let (mut ak_a, mut bk_a, mut ak_b, mut bk_b) = (
        vec![0.0; total],
        vec![0.0; total],
        vec![0.0; total],
        vec![0.0; total],
    );
    for y in 0..height {
        let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(height));
        for x in 0..width {
            let idx = y * width + x;
            if m[idx] == 0.0 {
                continue;
            }
            let (x0, x1) = (x.saturating_sub(radius), (x + radius + 1).min(width));
            let n = box_sum(&sat_m, stride, x0, y0, x1, y1);
            if n <= 0.0 {
                continue;
            }
            let mean_i = box_sum(&sat_i, stride, x0, y0, x1, y1) / n;
            let var_i = (box_sum(&sat_ii, stride, x0, y0, x1, y1) / n - mean_i * mean_i).max(0.0);
            let ma = box_sum(&sat_a, stride, x0, y0, x1, y1) / n;
            let mia = box_sum(&sat_ia, stride, x0, y0, x1, y1) / n;
            (ak_a[idx], bk_a[idx]) = linear_coeffs(mean_i, var_i, ma, mia, eps);
            let mb = box_sum(&sat_b, stride, x0, y0, x1, y1) / n;
            let mib = box_sum(&sat_ib, stride, x0, y0, x1, y1) / n;
            (ak_b[idx], bk_b[idx]) = linear_coeffs(mean_i, var_i, mb, mib, eps);
        }
    }
    let (sat_aka, sat_bka) = (
        build_sat(&ak_a, width, height),
        build_sat(&bk_a, width, height),
    );
    let (sat_akb, sat_bkb) = (
        build_sat(&ak_b, width, height),
        build_sat(&bk_b, width, height),
    );
    let mut out = lab.to_vec();
    for y in 0..height {
        let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(height));
        for x in 0..width {
            let idx = y * width + x;
            if m[idx] == 0.0 {
                continue;
            }
            let (x0, x1) = (x.saturating_sub(radius), (x + radius + 1).min(width));
            let n = box_sum(&sat_m, stride, x0, y0, x1, y1);
            if n <= 0.0 {
                continue;
            }
            let l = f64::from(lab[idx][0]);
            let qa = (box_sum(&sat_aka, stride, x0, y0, x1, y1) / n) * l
                + box_sum(&sat_bka, stride, x0, y0, x1, y1) / n;
            let qb = (box_sum(&sat_akb, stride, x0, y0, x1, y1) / n) * l
                + box_sum(&sat_bkb, stride, x0, y0, x1, y1) / n;
            if qa.is_finite() {
                out[idx][1] = qa as f32;
            }
            if qb.is_finite() {
                out[idx][2] = qb as f32;
            }
        }
    }
    out
}

/// Re-estimates each palette entry's Oklab `(L, a, b)` using a 10% trimmed mean over
/// pure `FlatInterior` pixels whose 5x5 neighborhood shares the same palette index.
pub fn reestimate_interior_palette(
    palette: &mut PaletteModel,
    lab: &[[f32; 3]],
    kinds: &[PixelKind],
    indices: &[u8],
    width: usize,
    height: usize,
) {
    let k_len = palette.lab.len();
    let total = width * height;
    if k_len == 0
        || width < 5
        || height < 5
        || lab.len() != total
        || kinds.len() != total
        || indices.len() != total
    {
        return;
    }
    let mut buckets: Vec<[Vec<f32>; 3]> = vec![[Vec::new(), Vec::new(), Vec::new()]; k_len];
    for y in 2..(height - 2) {
        for x in 2..(width - 2) {
            let idx = y * width + x;
            if kinds[idx] != PixelKind::FlatInterior {
                continue;
            }
            let label = indices[idx];
            if label == TRANSPARENT_INDEX || usize::from(label) >= k_len {
                continue;
            }
            if is_pure_5x5(indices, width, x, y, label) {
                let c = lab[idx];
                if c[0].is_finite() && c[1].is_finite() && c[2].is_finite() {
                    let b = &mut buckets[usize::from(label)];
                    b[0].push(c[0]);
                    b[1].push(c[1]);
                    b[2].push(c[2]);
                }
            }
        }
    }
    for (k, bucket) in buckets.iter_mut().enumerate() {
        if bucket[0].len() < MIN_INTERIOR_PIXELS {
            continue;
        }
        let (nl, na, nb) = (
            trimmed_mean_10(&mut bucket[0]),
            trimmed_mean_10(&mut bucket[1]),
            trimmed_mean_10(&mut bucket[2]),
        );
        if nl.is_finite() && na.is_finite() && nb.is_finite() {
            palette.lab[k] = [nl, na, nb];
            palette.rgb[k] = oklab::to_srgb(palette.lab[k]);
        }
    }
}

#[inline]
fn is_pure_5x5(indices: &[u8], width: usize, x: usize, y: usize, label: u8) -> bool {
    for ny in (y - 2)..=(y + 2) {
        let row = ny * width;
        for nx in (x - 2)..=(x + 2) {
            if indices[row + nx] != label {
                return false;
            }
        }
    }
    true
}

fn trimmed_mean_10(vals: &mut [f32]) -> f32 {
    vals.sort_by(f32::total_cmp);
    let n = vals.len();
    let trim = n / 10;
    let slice = &vals[trim..(n - trim)];
    (slice.iter().map(|&v| f64::from(v)).sum::<f64>() / slice.len() as f64) as f32
}
