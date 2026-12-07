//! Zero-allocation int8-quantized Tiny-MLP (`12 -> 24 -> 16 -> 4`) for perceptual
//! JPEG artifact, crisp logo, and thin typography profile classification.

use crate::tiny_mlp_profile_weights::{
    B1, B1_SCALE, B2, B2_SCALE, B3, B3_SCALE, W1, W1_SCALE, W2, W2_SCALE, W3, W3_SCALE,
};

const CONFIDENCE_THRESHOLD: f32 = 0.70;

/// Profile hint predicted by the Tiny-MLP classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileHint {
    NoisyJpegLogo,
    CrispLogoText,
    SmallTypography,
    Other,
}

#[inline]
fn srgb_to_oklab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let to_lin = |c: u8| -> f32 {
        let s = c as f32 * (1.0 / 255.0);
        if s <= 0.04045 {
            s * (1.0 / 12.92)
        } else {
            ((s + 0.055) * (1.0 / 1.055)).powf(2.4)
        }
    };
    let (rl, gl, bl) = (to_lin(r), to_lin(g), to_lin(b));
    let l = (0.412_221_46 * rl + 0.536_332_55 * gl + 0.051_445_995 * bl).cbrt();
    let m = (0.211_903_5 * rl + 0.680_699_5 * gl + 0.107_396_96 * bl).cbrt();
    let s = (0.088_302_46 * rl + 0.281_718_85 * gl + 0.629_978_7 * bl).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

#[inline]
fn oklab_dist(x: [f32; 3], y: [f32; 3]) -> f32 {
    let dl = x[0] - y[0];
    let da = x[1] - y[1];
    let db = x[2] - y[2];
    (dl * dl + da * da + db * db).sqrt()
}

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Extract 12 normalized `[0.0, 1.0]` perceptual Oklab and spatial-frequency features.
pub fn extract_profile_features(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> [f32; 12] {
    let px_count = width.saturating_mul(height);
    if width < 3 || height < 3 || rgb_bytes.len() < px_count * 3 {
        return [0.0; 12];
    }

    let mut row_prev = vec![[0.0f32; 3]; width];
    let mut row_curr = vec![[0.0f32; 3]; width];
    let mut row_next = vec![[0.0f32; 3]; width];
    let load_row = |y: usize, dst: &mut [[f32; 3]]| {
        let base = y * width * 3;
        for (x, slot) in dst.iter_mut().enumerate() {
            let i = base + x * 3;
            *slot = srgb_to_oklab(rgb_bytes[i], rgb_bytes[i + 1], rgb_bytes[i + 2]);
        }
    };

    load_row(0, &mut row_prev);
    load_row(1, &mut row_curr);

    let (mut blk_e, mut blk_n, mut int_e, mut int_n) = (0.0f32, 0usize, 0.0f32, 0usize);
    let (mut ring_sum, mut ring_n) = (0.0f32, 0usize);
    let (mut flat_n, mut ridge_n, mut coh_sum, mut coh_n) = (0usize, 0usize, 0.0f32, 0usize);
    let (mut osc_n, mut edge_n, mut lap_sum, mut lap_n) = (0usize, 0usize, 0.0f32, 0usize);
    let (mut grid2_zero, mut grid2_n) = (0usize, 0usize);
    let mut chroma_hist = [0u32; 32];
    let mut buckets = [0u64; 8];

    for y in 0..height {
        if y + 1 < height {
            load_row(y + 1, &mut row_next);
        } else {
            row_next.copy_from_slice(&row_curr);
        }
        for x in 0..width {
            let c = row_curr[x];
            let chroma = (c[1] * c[1] + c[2] * c[2]).sqrt();
            let bin = ((chroma * 2.0).clamp(0.0, 0.999) * 32.0) as usize;
            chroma_hist[bin] += 1;

            let bl = (c[0].clamp(0.0, 0.999) * 8.0) as usize;
            let ba = (((c[1] + 0.4) / 0.8).clamp(0.0, 0.999) * 8.0) as usize;
            let bb = (((c[2] + 0.4) / 0.8).clamp(0.0, 0.999) * 8.0) as usize;
            let b_idx = (bl * 64 + ba * 8 + bb).min(511);
            buckets[b_idx >> 6] |= 1u64 << (b_idx & 63);

            if x > 0 {
                let dl = (c[0] - row_curr[x - 1][0]).abs();
                if x % 8 == 0 {
                    blk_e += dl;
                    blk_n += 1;
                } else {
                    int_e += dl;
                    int_n += 1;
                }
                if x % 2 == 1 {
                    grid2_n += 1;
                    if oklab_dist(c, row_curr[x - 1]) < 0.005 {
                        grid2_zero += 1;
                    }
                }
            }
            if y > 0 {
                let dl = (c[0] - row_prev[x][0]).abs();
                if y % 8 == 0 {
                    blk_e += dl;
                    blk_n += 1;
                } else {
                    int_e += dl;
                    int_n += 1;
                }
            }

            if x > 0 && x + 1 < width && y > 0 && y + 1 < height {
                let (l_p, r_p, u_p, d_p) =
                    (row_curr[x - 1], row_curr[x + 1], row_prev[x], row_next[x]);
                let gx_l = 0.5 * (r_p[0] - l_p[0]);
                let gy_l = 0.5 * (d_p[0] - u_p[0]);
                let g_l = (gx_l * gx_l + gy_l * gy_l).sqrt();
                let gx_c = 0.5 * ((r_p[1] - l_p[1]).hypot(r_p[2] - l_p[2]));
                let gy_c = 0.5 * ((d_p[1] - u_p[1]).hypot(d_p[2] - u_p[2]));
                let g_tot = (g_l * g_l + gx_c * gx_c + gy_c * gy_c).sqrt();

                if g_tot < 0.012 {
                    flat_n += 1;
                }
                if g_l > 0.04 {
                    ring_sum += (gx_c + gy_c) / (g_l + 0.02);
                    ring_n += 1;
                    edge_n += 1;
                    let jxx = gx_l * gx_l;
                    let jyy = gy_l * gy_l;
                    let jxy = gx_l * gy_l;
                    coh_sum +=
                        ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / (jxx + jyy + 1.0e-5);
                    coh_n += 1;
                } else {
                    let lap =
                        (l_p[0] + r_p[0] - 2.0 * c[0]).abs() + (u_p[0] + d_p[0] - 2.0 * c[0]).abs();
                    lap_sum += lap;
                    lap_n += 1;
                }
                if (oklab_dist(c, l_p) > 0.06
                    && oklab_dist(c, r_p) > 0.06
                    && oklab_dist(l_p, r_p) < 0.04)
                    || (oklab_dist(c, u_p) > 0.06
                        && oklab_dist(c, d_p) > 0.06
                        && oklab_dist(u_p, d_p) < 0.04)
                {
                    ridge_n += 1;
                }
                let d1 = c[0] - l_p[0];
                let d2 = r_p[0] - c[0];
                if d1 * d2 < -2.5e-5 && d1.abs().min(d2.abs()) > 0.004 && g_l <= 0.05 {
                    osc_n += 1;
                }
            }
        }
        std::mem::swap(&mut row_prev, &mut row_curr);
        std::mem::swap(&mut row_curr, &mut row_next);
    }

    let interior_px = ((width - 2) * (height - 2)).max(1) as f32;
    let m_blk = blk_e / blk_n.max(1) as f32;
    let m_int = int_e / int_n.max(1) as f32;
    let block_ratio = ((m_blk / (m_int + 1.0e-4)) - 1.0).clamp(0.0, 2.0) * 0.5;
    let ring_ratio = (ring_sum / ring_n.max(1) as f32) * 0.5;
    let flat_frac = flat_n as f32 / interior_px;
    let ridge_dens = (ridge_n as f32 / interior_px) * 4.0;
    let coh = coh_sum / coh_n.max(1) as f32;
    let osc_rate = (osc_n as f32 / edge_n.max(1) as f32) * 0.25;
    let grid_score = grid2_zero as f32 / grid2_n.max(1) as f32;
    let lap_curv = (lap_sum / lap_n.max(1) as f32) * 20.0;

    let target_90 = (px_count as u32 * 9) / 10;
    let (mut acc, mut p90_bin) = (0u32, 0usize);
    for (b, &cnt) in chroma_hist.iter().enumerate() {
        acc += cnt;
        if acc >= target_90 {
            p90_bin = b;
            break;
        }
    }
    let p90_chroma = (p90_bin as f32 + 0.5) / 32.0;
    let aa_fringe = alpha
        .map(|a| {
            let n = a
                .iter()
                .take(px_count)
                .filter(|&&v| v > 0 && v < 255)
                .count();
            (n as f32 / px_count.max(1) as f32) * 4.0
        })
        .unwrap_or(0.0);
    let log_dim = (width.min(height) as f32).max(1.0).log2() / 11.0;
    let bucket_dens = buckets.iter().map(|w| w.count_ones()).sum::<u32>() as f32 / 128.0;

    [
        clamp01(block_ratio),
        clamp01(ring_ratio),
        clamp01(flat_frac),
        clamp01(ridge_dens),
        clamp01(coh),
        clamp01(osc_rate),
        clamp01(grid_score),
        clamp01(lap_curv),
        clamp01(p90_chroma),
        clamp01(aa_fringe),
        clamp01(log_dim),
        clamp01(bucket_dens),
    ]
}

/// Zero-allocation int8 quantized forward pass (`12 -> 24 -> 16 -> 4`) returning raw logits.
pub fn infer_profile_logits(features: &[f32; 12]) -> [f32; 4] {
    let mut h1 = [0.0f32; 24];
    for (i, h) in h1.iter_mut().enumerate() {
        let mut acc = (B1[i] as f32) * B1_SCALE;
        let row = &W1[i * 12..(i + 1) * 12];
        for j in 0..12 {
            acc += (row[j] as f32) * W1_SCALE * features[j];
        }
        *h = if acc > 0.0 { acc } else { 0.0 };
    }
    let mut h2 = [0.0f32; 16];
    for (i, h) in h2.iter_mut().enumerate() {
        let mut acc = (B2[i] as f32) * B2_SCALE;
        let row = &W2[i * 24..(i + 1) * 24];
        for j in 0..24 {
            acc += (row[j] as f32) * W2_SCALE * h1[j];
        }
        *h = if acc > 0.0 { acc } else { 0.0 };
    }
    let mut logits = [0.0f32; 4];
    for (i, out) in logits.iter_mut().enumerate() {
        let mut acc = (B3[i] as f32) * B3_SCALE;
        let row = &W3[i * 16..(i + 1) * 16];
        for j in 0..16 {
            acc += (row[j] as f32) * W3_SCALE * h2[j];
        }
        *out = if acc.is_finite() { acc } else { 0.0 };
    }
    logits
}

/// Predict profile hint with strict confidence gating (`>= 0.70`).
pub fn predict_profile_hint(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> Option<ProfileHint> {
    let feat = extract_profile_features(rgb_bytes, alpha, width, height);
    let logits = infer_profile_logits(&feat);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps = logits.map(|l| (l - max_l).exp());
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    let probs = exps.map(|e| e / sum);
    let (best_idx, best_p) = probs
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if !best_p.is_finite() || best_p < CONFIDENCE_THRESHOLD {
        return None;
    }
    match best_idx {
        0 => Some(ProfileHint::NoisyJpegLogo),
        1 => Some(ProfileHint::CrispLogoText),
        2 => Some(ProfileHint::SmallTypography),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tiny_mlp_profile_tests.rs"]
mod tests;
