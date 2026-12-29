//! Chroma-from-Luma (CfL) guided filtering and achromatic desaturation gate in Oklab.

use kurva_types::Oklab;

use crate::colorspace::WorkingBuffer;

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

    let guide: Vec<f32> = buf.oklab.iter().map(|c| c.l).collect();
    let chan_a: Vec<f32> = buf.oklab.iter().map(|c| c.a).collect();
    let chan_b: Vec<f32> = buf.oklab.iter().map(|c| c.b).collect();

    let out_a = guided_filter_channel(&guide, &chan_a, w, h, radius, eps);
    let out_b = guided_filter_channel(&guide, &chan_b, w, h, radius, eps);

    for i in 0..n {
        if buf.alpha[i] == 0 {
            continue;
        }
        let na = out_a[i];
        let nb = out_b[i];
        if !na.is_finite() || !nb.is_finite() {
            continue;
        }
        buf.oklab[i] = Oklab::new(buf.oklab[i].l, na, nb);
    }

    if gray_chroma_thresh > 0.0 {
        suppress_neutral_chroma_cast(buf, gray_chroma_thresh);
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
fn suppress_neutral_chroma_cast(buf: &mut WorkingBuffer, thresh: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let thresh_sq = thresh * thresh;
    let mag: Vec<f32> = buf
        .oklab
        .iter()
        .map(|c| (c.a * c.a + c.b * c.b).sqrt())
        .collect();
    let local_chroma = box_mean(&mag, w, h, 1);

    for (i, lab) in buf.oklab.iter_mut().enumerate() {
        if buf.alpha[i] == 0 {
            continue;
        }
        let c_sq = lab.a * lab.a + lab.b * lab.b;
        if c_sq < thresh_sq && local_chroma[i] < thresh * 1.15 {
            let mag_i = c_sq.sqrt();
            let scale = (mag_i / thresh).clamp(0.0, 1.0);
            // Quadratic attenuation snaps tiny DCT green/magenta casts cleanly to zero.
            let keep = scale * scale;
            *lab = Oklab::new(lab.l, lab.a * keep, lab.b * keep);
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
