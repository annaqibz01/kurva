//! sRGB/luma image artifact diagnostics, adaptive noise-floor estimation,
//! thin-stroke protection mask, and Auto mode classification.

use std::collections::BTreeSet;

use kurva_types::{ColorMode, DetailLevel, ImageDiagnostics};

use crate::colorspace::{luma_f32, srgb_dist_sq, WorkingBuffer};

/// Output of the diagnostic pass combining public metadata with internal guards.
#[derive(Debug, Clone)]
pub struct AnalysisResult {
    /// Measured diagnostics and predicted image category.
    pub diagnostics: ImageDiagnostics,
    /// Estimated sRGB noise floor in `[0.0, 28.0]` from flat interior variance.
    pub noise_floor_srgb: f32,
    /// Per-pixel mask (`true` = protected thin stroke / typography edge).
    pub stroke_mask: Vec<bool>,
}

/// Analyze JPEG blockiness, ringing, AA edges, transparency, noise floor, and thin strokes.
pub fn analyze_image(
    buf: &WorkingBuffer,
    requested_mode: ColorMode,
    requested_level: DetailLevel,
) -> AnalysisResult {
    let luma: Vec<f32> = buf.srgb.iter().map(|&c| luma_f32(c)).collect();
    let jpeg_block_score = measure_jpeg_blockiness(buf, &luma);
    let ringing_score = measure_ringing(buf, &luma);
    let aa_edge_ratio = measure_aa_edge_ratio(buf);
    let (unique_color_ratio, has_transparency, semi_transparent_ratio) = measure_color_stats(buf);
    let noise_floor_srgb = estimate_noise_floor_srgb(buf);
    let stroke_mask = build_stroke_mask(buf);
    let local_photo_ratio = crate::diagnostics_photo::measure_local_photo_tile_ratio(buf);

    let detected_mode = classify_mode(
        unique_color_ratio,
        aa_edge_ratio,
        jpeg_block_score,
        ringing_score,
        local_photo_ratio,
    );
    let resolved_mode = match requested_mode {
        ColorMode::Auto => detected_mode,
        explicit => explicit,
    };

    AnalysisResult {
        diagnostics: ImageDiagnostics {
            width: buf.width,
            height: buf.height,
            jpeg_block_score,
            ringing_score,
            aa_edge_ratio,
            unique_color_ratio,
            has_transparency,
            semi_transparent_ratio,
            detected_mode,
            resolved_mode,
            resolved_level: requested_level,
            denoise_applied: false,
        },
        noise_floor_srgb,
        stroke_mask,
    }
}

/// Estimate the sRGB noise floor from low-gradient interior pixel pairs.
///
/// Clean lossless PNGs yield `~0.0..1.5`, while compressed JPEGs produce noticeably higher
/// variation in visually flat regions. Samples deterministically with a bounded stride.
pub fn estimate_noise_floor_srgb(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 {
        return 0.0;
    }

    let stride = (((w * h) / 16_384).max(1) as f64).sqrt().ceil() as usize;
    let mut hist = [0u32; 256];
    let mut total = 0u64;

    let mut y = 1usize;
    while y + 1 < h {
        let row = y * w;
        let mut x = 1usize;
        while x + 1 < w {
            let idx = row + x;
            if buf.alpha[idx] >= 240 && buf.alpha[idx + 1] >= 240 && buf.alpha[idx + w] >= 240 {
                let c = buf.srgb[idx];
                let r = buf.srgb[idx + 1];
                let d = buf.srgb[idx + w];
                let max_d = c[0]
                    .abs_diff(r[0])
                    .max(c[1].abs_diff(r[1]))
                    .max(c[2].abs_diff(r[2]))
                    .max(c[0].abs_diff(d[0]))
                    .max(c[1].abs_diff(d[1]))
                    .max(c[2].abs_diff(d[2]));
                // Only accumulate flat/near-flat interior regions (ignore hard edges).
                if max_d <= 28 {
                    hist[max_d as usize] += 1;
                    total += 1;
                }
            }
            x += stride;
        }
        y += stride;
    }

    if total == 0 {
        return 0.0;
    }

    // 85th percentile of local flat variation captures JPEG DCT floor without over-flattening.
    let target = ((total as f64) * 0.85).ceil() as u64;
    let mut acc = 0u64;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt as u64;
        if acc >= target {
            return (val as f32).clamp(0.0, 28.0);
        }
    }
    0.0
}

/// Measure 8x8 JPEG block-seam periodicity by comparing phase 0 against phases 1..8 in luma.
fn measure_jpeg_blockiness(buf: &WorkingBuffer, luma: &[f32]) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 24 || h < 24 {
        return 1.0;
    }

    let mut sum = [0.0f64; 8];
    let mut cnt = [0u64; 8];
    let alpha = &buf.alpha;

    for y in 0..h {
        let row = y * w;
        let lrow = &luma[row..row + w];
        let arow = &alpha[row..row + w];
        for x in 1..w {
            if arow[x - 1] == 0 || arow[x] == 0 {
                continue;
            }
            let diff = (lrow[x - 1] - lrow[x]).abs() as f64;
            let p = x & 7;
            sum[p] += diff;
            cnt[p] += 1;
        }
    }

    for y in 1..h {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let l0 = &luma[r0..r0 + w];
        let l1 = &luma[r1..r1 + w];
        let a0 = &alpha[r0..r0 + w];
        let a1 = &alpha[r1..r1 + w];
        let p = y & 7;
        let mut row_sum = 0.0f64;
        let mut row_cnt = 0u64;
        for x in 0..w {
            if a0[x] == 0 || a1[x] == 0 {
                continue;
            }
            row_sum += (l0[x] - l1[x]).abs() as f64;
            row_cnt += 1;
        }
        sum[p] += row_sum;
        cnt[p] += row_cnt;
    }

    let mut means = [0.0f64; 8];
    for i in 0..8 {
        if cnt[i] == 0 {
            return 1.0;
        }
        means[i] = sum[i] / cnt[i] as f64;
    }

    if means[0] <= means[1] * 1.04 || means[0] <= means[7] * 1.04 {
        return 1.0;
    }

    let mut inner = [
        means[1], means[2], means[3], means[4], means[5], means[6], means[7],
    ];
    inner.sort_by(|a, b| a.total_cmp(b));
    let median = inner[3];
    if median < 1e-5 {
        return 1.0;
    }
    (means[0] / median).clamp(0.0, 10.0) as f32
}

/// Measure true oscillatory ringing overshoot next to strong luminance edges.
fn measure_ringing(buf: &WorkingBuffer, luma: &[f32]) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 5 || h < 5 {
        return 0.0;
    }

    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    let alpha = &buf.alpha;
    for y in 2..(h - 2) {
        let row = y * w;
        let lrow = &luma[row..row + w];
        let arow = &alpha[row..row + w];
        for x in 2..(w - 2) {
            if arow[x] < 200 {
                continue;
            }
            let c = lrow[x];
            let l1 = lrow[x - 1];
            let r1 = lrow[x + 1];
            let min_nb = l1.min(r1);
            let max_nb = l1.max(r1);
            let overshoot = (min_nb - c).max(c - max_nb).max(0.0);
            if overshoot > 0.012 && overshoot < 0.14 {
                let l2 = lrow[x - 2];
                let r2 = lrow[x + 2];
                let edge_near = (l2 - l1).abs().max((r1 - r2).abs());
                if edge_near > 0.16 {
                    sum += overshoot as f64;
                }
            }
            cnt += 1;
        }
    }

    if cnt == 0 {
        return 0.0;
    }
    (sum / cnt as f64).clamp(0.0, 1.0) as f32
}

/// Estimate the fraction of strong edge pixels lying collinearly between neighbor colors in sRGB.
fn measure_aa_edge_ratio(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return 0.0;
    }

    let mut edge_cnt = 0u64;
    let mut aa_cnt = 0u64;
    const SPAN_SQ: u32 = 36 * 36;

    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let idx = row + x;
            if buf.alpha[idx] < 240 {
                continue;
            }
            let left = buf.srgb[idx - 1];
            let right = buf.srgb[idx + 1];
            let span_sq = srgb_dist_sq(left, right);
            if span_sq <= SPAN_SQ {
                continue;
            }
            edge_cnt += 1;
            let cur = buf.srgb[idx];
            let dl_sq = srgb_dist_sq(cur, left);
            let dr_sq = srgb_dist_sq(cur, right);
            if dl_sq > 25 && dr_sq > 25 {
                let span = (span_sq as f32).sqrt();
                let d_l = (dl_sq as f32).sqrt();
                let d_r = (dr_sq as f32).sqrt();
                if (d_l + d_r) <= span * 1.18 {
                    aa_cnt += 1;
                }
            }
        }
    }

    if edge_cnt == 0 {
        return 0.0;
    }
    (aa_cnt as f64 / edge_cnt as f64) as f32
}

/// Quantize into a coarse deterministic `BTreeSet` (5-bit sRGB) to gauge palette complexity & alpha.
fn measure_color_stats(buf: &WorkingBuffer) -> (f32, bool, f32) {
    let total = buf.len();
    if total == 0 {
        return (0.0, false, 0.0);
    }

    let mut seen = BTreeSet::new();
    let mut opaque_cnt = 0u64;
    let mut transparent_cnt = 0u64;
    let mut semi_cnt = 0u64;
    let stride = (total / 4096).max(1);

    for (i, &a) in buf.alpha.iter().enumerate() {
        if a == 0 {
            transparent_cnt += 1;
            continue;
        }
        if a < 255 {
            semi_cnt += 1;
        }
        opaque_cnt += 1;
        if i % stride == 0 {
            let [r, g, b] = buf.srgb[i];
            let key = (((r >> 3) as u16) << 10) | (((g >> 3) as u16) << 5) | ((b >> 3) as u16);
            seen.insert(key);
        }
    }

    let sampled = opaque_cnt.div_ceil(stride as u64).max(1);
    let unique_ratio = (seen.len() as f64 / sampled as f64).clamp(0.0, 1.0) as f32;
    let has_transparency = transparent_cnt > 0;
    let semi_ratio = (semi_cnt as f64 / total as f64) as f32;
    (unique_ratio, has_transparency, semi_ratio)
}

/// Detect narrow 1-2 px contrasting ridges/valleys in sRGB to guard typography during cleanup.
pub fn build_stroke_mask(buf: &WorkingBuffer) -> Vec<bool> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut mask = vec![false; buf.len()];
    if w < 3 || h < 3 {
        return mask;
    }

    const MIN_CONTRAST_SQ: u32 = 42 * 42;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let idx = row + x;
            if buf.alpha[idx] == 0 {
                continue;
            }
            let c = buf.srgb[idx];

            let dl_h = srgb_dist_sq(c, buf.srgb[idx - 1]);
            let dr_h = srgb_dist_sq(c, buf.srgb[idx + 1]);
            let ridge_h = if dl_h > MIN_CONTRAST_SQ && dr_h > MIN_CONTRAST_SQ {
                let end_h = srgb_dist_sq(buf.srgb[idx - 1], buf.srgb[idx + 1]);
                (end_h as f32) < (dl_h.min(dr_h) as f32) * 0.4225
            } else {
                false
            };

            let ridge_v = if !ridge_h {
                let du_v = srgb_dist_sq(c, buf.srgb[idx - w]);
                let dd_v = srgb_dist_sq(c, buf.srgb[idx + w]);
                if du_v > MIN_CONTRAST_SQ && dd_v > MIN_CONTRAST_SQ {
                    let end_v = srgb_dist_sq(buf.srgb[idx - w], buf.srgb[idx + w]);
                    (end_v as f32) < (du_v.min(dd_v) as f32) * 0.4225
                } else {
                    false
                }
            } else {
                false
            };

            if ridge_h || ridge_v {
                mask[idx] = true;
            }
        }
    }

    mask
}

/// Classify image category from objective diagnostics.
fn classify_mode(
    unique_color_ratio: f32,
    aa_edge_ratio: f32,
    jpeg_block_score: f32,
    ringing_score: f32,
    local_photo_ratio: f32,
) -> ColorMode {
    if unique_color_ratio >= 0.36 || local_photo_ratio >= 0.04 {
        return ColorMode::Photo;
    }
    if aa_edge_ratio >= 0.22 || jpeg_block_score >= 1.18 || ringing_score >= 0.008 {
        return ColorMode::LogoAa;
    }
    ColorMode::Logo
}
