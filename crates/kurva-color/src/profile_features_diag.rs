//! Auxiliary diagnostic kernels for the 64-feature `Profile` extractor.

use crate::oklab_soa::OklabSoaBuffer;

#[inline]
pub(crate) fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(crate) fn hist_quantile(hist: &[u32; 256], total: u32, num: u32, den: u32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let target = ((u64::from(total) * u64::from(num)) / u64::from(den)).max(1);
    let mut acc = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        acc += u64::from(c);
        if acc >= target {
            return (i as f32 + 0.5) / 256.0;
        }
    }
    1.0
}

pub(crate) fn compute_repeat_score(soa: &OklabSoaBuffer, factor: usize) -> f32 {
    let (w, h) = (soa.width, soa.height);
    if factor < 2 || w < factor * 2 || h < factor * 2 {
        return 0.0;
    }
    let (mut matched, mut total) = (0usize, 0usize);
    for by in 0..(h / factor) {
        let y0 = by * factor;
        for bx in 0..(w / factor) {
            let x0 = bx * factor;
            let idx0 = y0 * w + x0;
            let (l0, a0, b0) = (soa.l[idx0], soa.a[idx0], soa.b[idx0]);
            total += 1;
            let mut same = true;
            for dy in 0..factor {
                for dx in 0..factor {
                    let i = (y0 + dy) * w + (x0 + dx);
                    if (soa.l[i] - l0).abs() > 0.004
                        || (soa.a[i] - a0).abs() > 0.004
                        || (soa.b[i] - b0).abs() > 0.004
                    {
                        same = false;
                        break;
                    }
                }
                if !same {
                    break;
                }
            }
            if same {
                matched += 1;
            }
        }
    }
    matched as f32 / total.max(1) as f32
}

/// Compute small foreground connected-component statistics (`count_norm`, `area_mean`, `aspect_mean`, `fill_mean`).
pub(crate) fn small_component_stats(soa: &OklabSoaBuffer) -> [f32; 4] {
    let (w, h) = (soa.width, soa.height);
    let n = w * h;
    if w < 4 || h < 4 || n == 0 {
        return [0.0; 4];
    }
    // Determine dominant border luminance as background reference.
    let mut border_sum = 0.0f32;
    let mut border_cnt = 0usize;
    for x in 0..w {
        border_sum += soa.l[x] + soa.l[(h - 1) * w + x];
        border_cnt += 2;
    }
    for y in 1..h.saturating_sub(1) {
        border_sum += soa.l[y * w] + soa.l[y * w + (w - 1)];
        border_cnt += 2;
    }
    let bg_l = border_sum / border_cnt.max(1) as f32;
    let fg: Vec<bool> = soa.l.iter().map(|&l| (l - bg_l).abs() > 0.10).collect();

    let mut visited = vec![false; n];
    let mut stack = Vec::new();
    let (mut cc_count, mut small_count) = (0usize, 0usize);
    let (mut area_sum, mut aspect_sum, mut fill_sum) = (0.0f32, 0.0f32, 0.0f32);

    for start in 0..n {
        if !fg[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let (mut area, mut min_x, mut max_x, mut min_y, mut max_y) = (0usize, w, 0usize, h, 0usize);
        while let Some(idx) = stack.pop() {
            let (x, y) = (idx % w, idx / w);
            area += 1;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            if x > 0 && fg[idx - 1] && !visited[idx - 1] {
                visited[idx - 1] = true;
                stack.push(idx - 1);
            }
            if x + 1 < w && fg[idx + 1] && !visited[idx + 1] {
                visited[idx + 1] = true;
                stack.push(idx + 1);
            }
            if y > 0 && fg[idx - w] && !visited[idx - w] {
                visited[idx - w] = true;
                stack.push(idx - w);
            }
            if y + 1 < h && fg[idx + w] && !visited[idx + w] {
                visited[idx + w] = true;
                stack.push(idx + w);
            }
        }
        cc_count += 1;
        if (4..=256).contains(&area) {
            small_count += 1;
            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            area_sum += area as f32 / 256.0;
            aspect_sum += bw.min(bh) / bw.max(bh).max(1.0);
            fill_sum += area as f32 / (bw * bh).max(1.0);
        }
    }

    let small_f = small_count.max(1) as f32;
    let norm_denom = (n as f32 / 256.0).max(1.0);
    [
        clamp01(small_count as f32 / norm_denom),
        if small_count > 0 {
            clamp01(area_sum / small_f)
        } else {
            0.0
        },
        if cc_count > 0 && small_count > 0 {
            clamp01(aspect_sum / small_f)
        } else {
            0.0
        },
        if small_count > 0 {
            clamp01(fill_sum / small_f)
        } else {
            0.0
        },
    ]
}

pub(crate) fn border_uniformity(soa: &OklabSoaBuffer) -> f32 {
    let (w, h) = (soa.width, soa.height);
    if w == 0 || h == 0 {
        return 0.0;
    }
    let (l0, a0, b0) = (soa.l[0], soa.a[0], soa.b[0]);
    let (mut same, mut total) = (0usize, 0usize);
    let mut check = |idx: usize| {
        total += 1;
        let d = (soa.l[idx] - l0).hypot((soa.a[idx] - a0).hypot(soa.b[idx] - b0));
        if d < 0.025 {
            same += 1;
        }
    };
    for x in 0..w {
        check(x);
        check((h - 1) * w + x);
    }
    for y in 1..h.saturating_sub(1) {
        check(y * w);
        check(y * w + (w - 1));
    }
    same as f32 / total.max(1) as f32
}
