//! Chroma-from-Luma (CfL) guided filtering and achromatic desaturation gate in YCbCr.

use crate::colorspace::{rgb_to_ycbcr, ycbcr_to_rgb, WorkingBuffer};

/// Apply `O(n)` separable CfL guided filtering to snap 4:2:0 chroma back to crisp luma edges,
/// followed by an achromatic desaturation gate removing faint JPEG chroma casts on neutral tones.
pub fn apply_cfl_guided_filter(
    buf: &mut WorkingBuffer,
    radius: usize,
    eps: f32,
    gray_chroma_thresh: f32,
) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = buf.len();
    if w < 3 || h < 3 || n == 0 || radius == 0 {
        return;
    }

    let mut guide = Vec::with_capacity(n);
    let mut chan_cb = Vec::with_capacity(n);
    let mut chan_cr = Vec::with_capacity(n);
    for &px in &buf.srgb {
        let [y, cb, cr] = rgb_to_ycbcr(px);
        guide.push(y);
        chan_cb.push(cb);
        chan_cr.push(cr);
    }

    let mut out_cb = guided_filter_channel(&guide, &chan_cb, w, h, radius, eps);
    let mut out_cr = guided_filter_channel(&guide, &chan_cr, w, h, radius, eps);

    if gray_chroma_thresh > 0.0 {
        suppress_neutral_chroma_cast(
            &mut out_cb,
            &mut out_cr,
            &buf.alpha,
            w,
            h,
            gray_chroma_thresh,
        );
    }

    for i in 0..n {
        if buf.alpha[i] == 0 {
            continue;
        }
        let cb = out_cb[i];
        let cr = out_cr[i];
        if !cb.is_finite() || !cr.is_finite() {
            continue;
        }
        buf.srgb[i] = ycbcr_to_rgb(guide[i], cb, cr);
    }
}

/// Filter a single chroma channel `p` guided by luminance `guide` using separable box means.
fn guided_filter_channel(
    guide: &[f32],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = guide.len();
    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for i in 0..n {
        let g = guide[i];
        ii[i] = g * g;
        ip[i] = g * p[i];
    }

    let mean_i = box_mean(guide, w, h, radius);
    let mean_p = box_mean(p, w, h, radius);
    let mean_ii = box_mean(&ii, w, h, radius);
    let mean_ip = box_mean(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let var_i = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
        let cov_ip = mean_ip[i] - mean_i[i] * mean_p[i];
        let ai = cov_ip / (var_i + eps);
        a[i] = ai;
        b[i] = mean_p[i] - ai * mean_i[i];
    }

    let mean_a = box_mean(&a, w, h, radius);
    let mean_b = box_mean(&b, w, h, radius);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = mean_a[i] * guide[i] + mean_b[i];
    }
    out
}

/// Gently contract faint chroma casts toward exact neutral `(0, 0)` on achromatic regions.
fn suppress_neutral_chroma_cast(
    cb: &mut [f32],
    cr: &mut [f32],
    alpha: &[u8],
    w: usize,
    h: usize,
    thresh: f32,
) {
    let thresh_sq = thresh * thresh;
    let mag: Vec<f32> = cb
        .iter()
        .zip(cr.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .collect();
    let local_chroma = box_mean(&mag, w, h, 1);

    for i in 0..cb.len() {
        if alpha[i] == 0 {
            continue;
        }
        let u = cb[i];
        let v = cr[i];
        let c_sq = u * u + v * v;
        if c_sq < thresh_sq && local_chroma[i] < thresh * 1.15 {
            let scale = (c_sq.sqrt() / thresh).clamp(0.0, 1.0);
            let keep = scale * scale;
            cb[i] = u * keep;
            cr[i] = v * keep;
        }
    }
}

/// `O(n)` separable sliding-window box mean (horizontal then vertical).
fn box_mean(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let n = src.len();
    let mut tmp = vec![0.0f32; n];
    let mut dst = vec![0.0f32; n];

    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        let init_end = radius.min(w - 1);
        for x in 0..=init_end {
            sum += src[row + x];
            cnt += 1;
        }
        for x in 0..w {
            tmp[row + x] = sum / cnt as f32;
            let rem = x.wrapping_sub(radius);
            if x >= radius && rem < w {
                sum -= src[row + rem];
                cnt -= 1;
            }
            let add = x + radius + 1;
            if add < w {
                sum += src[row + add];
                cnt += 1;
            }
        }
    }

    for x in 0..w {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        let init_end = radius.min(h - 1);
        for y in 0..=init_end {
            sum += tmp[y * w + x];
            cnt += 1;
        }
        for y in 0..h {
            dst[y * w + x] = sum / cnt as f32;
            let rem = y.wrapping_sub(radius);
            if y >= radius && rem < h {
                sum -= tmp[rem * w + x];
                cnt -= 1;
            }
            let add = y + radius + 1;
            if add < h {
                sum += tmp[add * w + x];
                cnt += 1;
            }
        }
    }

    dst
}
