//! Gradient histogram, ramp linearity, thin-stroke, and halo pass for the 64-feature Profile extractor.

use crate::oklab_soa::OklabSoaBuffer;
use crate::profile_features_diag::clamp01;

#[inline]
fn ok_dist(soa: &OklabSoaBuffer, i: usize, j: usize) -> f32 {
    let dl = soa.l[i] - soa.l[j];
    let da = soa.a[i] - soa.a[j];
    let db = soa.b[i] - soa.b[j];
    (dl * dl + da * da + db * db).sqrt()
}

pub(crate) fn fill_gradient_and_halo(soa: &OklabSoaBuffer, feat: &mut [f32; 64]) {
    let (w, h) = (soa.width, soa.height);
    let mut g_hist = [0u32; 8];
    let (mut flat_n, mut edge_n, mut ring_s, mut bleed_s, mut osc_n, mut lap_s, mut lap_n) =
        (0usize, 0usize, 0.0f32, 0.0f32, 0usize, 0.0f32, 0usize);
    let (mut smooth_n, mut ramp_lin_n, mut coh_s, mut coh_n) = (0usize, 0usize, 0.0f32, 0usize);
    let (mut thin1_n, mut thin2_n, mut sharp_n, mut fringe_n, mut dark_halo, mut white_halo) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut gxx_all, mut gyy_all, mut gxy_all) = (0.0f32, 0.0f32, 0.0f32);

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let (li, ri, ui, di) = (idx - 1, idx + 1, idx - w, idx + w);
            let gx_l = 0.5 * (soa.l[ri] - soa.l[li]);
            let gy_l = 0.5 * (soa.l[di] - soa.l[ui]);
            let g_l = gx_l.hypot(gy_l);
            let g_c = (0.5 * (soa.a[ri] - soa.a[li]).hypot(soa.b[ri] - soa.b[li]))
                .hypot(0.5 * (soa.a[di] - soa.a[ui]).hypot(soa.b[di] - soa.b[ui]));
            let g_tot = g_l.hypot(g_c);
            gxx_all += gx_l * gx_l;
            gyy_all += gy_l * gy_l;
            gxy_all += gx_l * gy_l;

            let bin = if g_tot < 0.004 {
                0
            } else if g_tot < 0.012 {
                1
            } else if g_tot < 0.025 {
                2
            } else if g_tot < 0.05 {
                3
            } else if g_tot < 0.10 {
                4
            } else if g_tot < 0.20 {
                5
            } else if g_tot < 0.35 {
                6
            } else {
                7
            };
            g_hist[bin] += 1;

            let lap = (soa.l[li] + soa.l[ri] - 2.0 * soa.l[idx]).abs()
                + (soa.l[ui] + soa.l[di] - 2.0 * soa.l[idx]).abs();
            if g_tot < 0.012 {
                flat_n += 1;
            }
            if g_tot > 0.002 && g_tot < 0.04 {
                smooth_n += 1;
                if lap / (g_l + 1.0e-4) < 0.35 {
                    ramp_lin_n += 1;
                }
            }
            if g_l > 0.04 {
                edge_n += 1;
                ring_s += g_c / (g_l + 0.02);
                bleed_s += g_c / (g_tot + 1.0e-4);
                let (jxx, jyy, jxy) = (gx_l * gx_l, gy_l * gy_l, gx_l * gy_l);
                coh_s += ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / (jxx + jyy + 1.0e-5);
                coh_n += 1;
                if lap < g_l * 0.8 {
                    sharp_n += 1;
                }
            } else {
                lap_s += lap;
                lap_n += 1;
            }
            let (d1, d2) = (soa.l[idx] - soa.l[li], soa.l[ri] - soa.l[idx]);
            if d1 * d2 < -2.5e-5 && d1.abs().min(d2.abs()) > 0.004 && g_l <= 0.05 {
                osc_n += 1;
            }
            if (ok_dist(soa, idx, li) > 0.06
                && ok_dist(soa, idx, ri) > 0.06
                && ok_dist(soa, li, ri) < 0.04)
                || (ok_dist(soa, idx, ui) > 0.06
                    && ok_dist(soa, idx, di) > 0.06
                    && ok_dist(soa, ui, di) < 0.04)
            {
                thin1_n += 1;
            }
            if (x + 2 < w
                && ok_dist(soa, idx, li) > 0.06
                && ok_dist(soa, idx + 1, idx + 2) > 0.06
                && ok_dist(soa, idx, idx + 1) < 0.04)
                || (y + 2 < h
                    && ok_dist(soa, idx, ui) > 0.06
                    && ok_dist(soa, idx + w, idx + 2 * w) > 0.06
                    && ok_dist(soa, idx, idx + w) < 0.04)
            {
                thin2_n += 1;
            }
            let (min_lr, max_lr) = (soa.l[li].min(soa.l[ri]), soa.l[li].max(soa.l[ri]));
            if (soa.l[idx] > min_lr + 0.02 && soa.l[idx] < max_lr - 0.02)
                && (max_lr - min_lr) > 0.12
            {
                fringe_n += 1;
            }
            if soa.l[idx] + 0.04 < min_lr || soa.l[idx] + 0.04 < soa.l[ui].min(soa.l[di]) {
                dark_halo += 1;
            }
            if soa.l[idx] > max_lr + 0.04 || soa.l[idx] > soa.l[ui].max(soa.l[di]) + 0.04 {
                white_halo += 1;
            }
        }
    }

    let int_px = ((w - 2) * (h - 2)).max(1) as f32;
    feat[19] = clamp01(flat_n as f32 / int_px);
    feat[27] = clamp01((ring_s / edge_n.max(1) as f32) * 0.5);
    feat[28] = clamp01(bleed_s / edge_n.max(1) as f32);
    feat[30] = clamp01((osc_n as f32 / edge_n.max(1) as f32) * 0.25);
    feat[31] = clamp01((lap_s / lap_n.max(1) as f32) * 20.0);
    for (b, &cnt) in g_hist.iter().enumerate() {
        feat[36 + b] = clamp01(cnt as f32 / int_px);
    }
    feat[44] = clamp01(smooth_n as f32 / int_px);
    feat[45] = clamp01(ramp_lin_n as f32 / smooth_n.max(1) as f32);
    feat[46] = clamp01(coh_s / coh_n.max(1) as f32);
    feat[47] = clamp01((thin1_n as f32 / int_px) * 4.0);
    feat[48] = clamp01((thin2_n as f32 / int_px) * 4.0);
    feat[49] = clamp01(edge_n as f32 / int_px);
    feat[50] = clamp01(sharp_n as f32 / edge_n.max(1) as f32);
    feat[51] = clamp01(
        ((gxx_all - gyy_all).powi(2) + 4.0 * gxy_all * gxy_all).sqrt()
            / (gxx_all + gyy_all + 1.0e-5),
    );
    feat[54] = clamp01((fringe_n as f32 / int_px) * 4.0);
    feat[55] = clamp01((dark_halo as f32 / int_px) * 4.0);
    feat[56] = clamp01((white_halo as f32 / int_px) * 4.0);
}
