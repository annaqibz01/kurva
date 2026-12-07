//! Interior pass kernels for the 64-feature `Profile` diagnostic extractor.

use crate::oklab_soa::OklabSoaBuffer;
use crate::profile_features_diag::{clamp01, compute_repeat_score, hist_quantile};

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

pub(crate) fn fill_quantiles_and_grid(soa: &OklabSoaBuffer, feat: &mut [f32; 64]) {
    let (w, h) = (soa.width, soa.height);
    let (mut b4, mut b8, mut b16, mut b32) = (0u64, vec![0u64; 8], vec![0u64; 64], vec![0u64; 512]);
    let (mut hl, mut ha, mut hb) = ([0u32; 256], [0u32; 256], [0u32; 256]);
    let (mut px_l, mut px_n, mut py_l, mut py_n) =
        ([0.0f32; 8], [0usize; 8], [0.0f32; 8], [0usize; 8]);
    let (mut px_c, mut py_c) = ([0.0f32; 8], [0.0f32; 8]);
    let (mut c420_x0, mut c420_xn, mut c420_y0, mut c420_yn) = (0usize, 0usize, 0usize, 0usize);
    let (mut sub4_b, mut sub4_bn, mut sub4_i, mut sub4_in) = (0.0f32, 0usize, 0.0f32, 0usize);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (l, a, b) = (soa.l[idx], soa.a[idx], soa.b[idx]);
            let nl = l.clamp(0.0, 0.9999);
            let na = ((a + 0.4) / 0.8).clamp(0.0, 0.9999);
            let nb = ((b + 0.4) / 0.8).clamp(0.0, 0.9999);
            hl[(nl * 256.0) as usize] += 1;
            ha[(na * 256.0) as usize] += 1;
            hb[(nb * 256.0) as usize] += 1;
            b4 |= 1u64
                << (((nl * 4.0) as usize) * 16 + ((na * 4.0) as usize) * 4 + (nb * 4.0) as usize);
            set_bit(
                &mut b8,
                ((nl * 8.0) as usize) * 64 + ((na * 8.0) as usize) * 8 + (nb * 8.0) as usize,
            );
            set_bit(
                &mut b16,
                ((nl * 16.0) as usize) * 256 + ((na * 16.0) as usize) * 16 + (nb * 16.0) as usize,
            );
            set_bit(
                &mut b32,
                ((nl * 32.0) as usize) * 1024 + ((na * 32.0) as usize) * 32 + (nb * 32.0) as usize,
            );

            if x > 0 {
                let dl = (l - soa.l[idx - 1]).abs();
                let dc = (a - soa.a[idx - 1]).hypot(b - soa.b[idx - 1]);
                let p = x & 7;
                px_l[p] += dl;
                px_c[p] += dc;
                px_n[p] += 1;
                if x & 3 == 0 {
                    sub4_b += dl;
                    sub4_bn += 1;
                } else {
                    sub4_i += dl;
                    sub4_in += 1;
                }
                if x & 1 == 1 {
                    c420_xn += 1;
                    if dc < 0.005 {
                        c420_x0 += 1;
                    }
                }
            }
            if y > 0 {
                let dl = (l - soa.l[idx - w]).abs();
                let dc = (a - soa.a[idx - w]).hypot(b - soa.b[idx - w]);
                let p = y & 7;
                py_l[p] += dl;
                py_c[p] += dc;
                py_n[p] += 1;
                if y & 3 == 0 {
                    sub4_b += dl;
                    sub4_bn += 1;
                } else {
                    sub4_i += dl;
                    sub4_in += 1;
                }
                if y & 1 == 1 {
                    c420_yn += 1;
                    if dc < 0.005 {
                        c420_y0 += 1;
                    }
                }
            }
        }
    }

    let tot = (w * h) as u32;
    feat[0] = clamp01(b4.count_ones() as f32 / 64.0);
    feat[1] =
        clamp01((1.0 + b8.iter().map(|v| v.count_ones()).sum::<u32>() as f32).ln() / 513.0f32.ln());
    feat[2] = clamp01(
        (1.0 + b16.iter().map(|v| v.count_ones()).sum::<u32>() as f32).ln() / 4097.0f32.ln(),
    );
    feat[3] = clamp01(
        (1.0 + b32.iter().map(|v| v.count_ones()).sum::<u32>() as f32).ln() / 32769.0f32.ln(),
    );
    for (k, &(num, den)) in [(1, 10), (1, 4), (1, 2), (3, 4), (9, 10)]
        .iter()
        .enumerate()
    {
        feat[4 + k] = hist_quantile(&hl, tot, num, den);
        feat[9 + k] = hist_quantile(&ha, tot, num, den);
        feat[14 + k] = hist_quantile(&hb, tot, num, den);
    }

    let (mut xr, mut yr, mut cr) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for p in 0..8 {
        let ix_sum: f32 = (0..8).filter(|&q| q != p).map(|q| px_l[q]).sum();
        let ix_cnt: usize = (0..8).filter(|&q| q != p).map(|q| px_n[q]).sum();
        let iy_sum: f32 = (0..8).filter(|&q| q != p).map(|q| py_l[q]).sum();
        let iy_cnt: usize = (0..8).filter(|&q| q != p).map(|q| py_n[q]).sum();
        xr[p] = ((px_l[p] / px_n[p].max(1) as f32) / (ix_sum / ix_cnt.max(1) as f32 + 1.0e-4)
            - 1.0)
            .clamp(0.0, 2.0)
            * 0.5;
        yr[p] = ((py_l[p] / py_n[p].max(1) as f32) / (iy_sum / iy_cnt.max(1) as f32 + 1.0e-4)
            - 1.0)
            .clamp(0.0, 2.0)
            * 0.5;
        let ic_sum: f32 = (0..8).filter(|&q| q != p).map(|q| px_c[q] + py_c[q]).sum();
        let ic_cnt: usize = (0..8).filter(|&q| q != p).map(|q| px_n[q] + py_n[q]).sum();
        cr[p] = (((px_c[p] + py_c[p]) / (px_n[p] + py_n[p]).max(1) as f32)
            / (ic_sum / ic_cnt.max(1) as f32 + 1.0e-4)
            - 1.0)
            .clamp(0.0, 2.0)
            * 0.5;
    }
    let max_xr = xr.iter().copied().fold(0.0f32, f32::max);
    let max_yr = yr.iter().copied().fold(0.0f32, f32::max);
    let mut all_r = [0.0f32; 16];
    all_r[..8].copy_from_slice(&xr);
    all_r[8..].copy_from_slice(&yr);
    all_r.sort_by(f32::total_cmp);
    feat[20] = clamp01(max_xr);
    feat[21] = clamp01(max_yr);
    feat[22] = clamp01(0.5 * (xr[0] + yr[0]));
    feat[23] = clamp01(
        xr[1..]
            .iter()
            .chain(yr[1..].iter())
            .copied()
            .fold(0.0f32, f32::max),
    );
    feat[24] = clamp01((max_xr.max(max_yr) - all_r[8]).max(0.0));
    feat[25] = clamp01(c420_x0 as f32 / c420_xn.max(1) as f32);
    feat[26] = clamp01(c420_y0 as f32 / c420_yn.max(1) as f32);
    feat[29] = clamp01(
        ((sub4_b / sub4_bn.max(1) as f32) / (sub4_i / sub4_in.max(1) as f32 + 1.0e-4) - 1.0)
            .clamp(0.0, 2.0)
            * 0.5,
    );
    feat[32] = clamp01(cr.iter().copied().fold(0.0f32, f32::max));
    feat[33] = clamp01(compute_repeat_score(soa, 2));
    feat[34] = clamp01(compute_repeat_score(soa, 3));
    feat[35] = clamp01(compute_repeat_score(soa, 4));
}
