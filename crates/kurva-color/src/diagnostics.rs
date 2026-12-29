//! Image artifact diagnostics, thin-stroke protection mask, and Auto mode classification.

use std::collections::BTreeSet;

use kurva_types::{ColorMode, DetailLevel, ImageDiagnostics};

use crate::colorspace::WorkingBuffer;

/// Output of the diagnostic pass combining public metadata with the internal stroke guard mask.
#[derive(Debug, Clone)]
pub struct AnalysisResult {
    /// Measured diagnostics and predicted image category.
    pub diagnostics: ImageDiagnostics,
    /// Per-pixel mask (`true` = protected thin stroke / typography edge).
    pub stroke_mask: Vec<bool>,
}

/// Analyze JPEG blockiness, ringing, AA edges, transparency, and thin strokes.
pub fn analyze_image(
    buf: &WorkingBuffer,
    requested_mode: ColorMode,
    requested_level: DetailLevel,
) -> AnalysisResult {
    let jpeg_block_score = measure_jpeg_blockiness(buf);
    let ringing_score = measure_ringing(buf);
    let aa_edge_ratio = measure_aa_edge_ratio(buf);
    let (unique_color_ratio, has_transparency, semi_transparent_ratio) = measure_color_stats(buf);
    let stroke_mask = build_stroke_mask(buf);

    let detected_mode = classify_mode(
        unique_color_ratio,
        aa_edge_ratio,
        jpeg_block_score,
        ringing_score,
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
        stroke_mask,
    }
}

/// Measure 8x8 JPEG block-seam periodicity by comparing phase 0 against phases 1..8.
///
/// Clean PNGs with symmetric geometry lack a consistent periodic peak at `x % 8 == 0` /
/// `y % 8 == 0` relative to both adjacent phases (`1` and `7`) and the interior median.
fn measure_jpeg_blockiness(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 24 || h < 24 {
        return 1.0;
    }

    let mut sum = [0.0f64; 8];
    let mut cnt = [0u64; 8];

    for y in 0..h {
        let row = y * w;
        for x in 1..w {
            let a = row + x - 1;
            let b = row + x;
            if buf.alpha[a] == 0 || buf.alpha[b] == 0 {
                continue;
            }
            let diff = (buf.oklab[a].l - buf.oklab[b].l).abs() as f64;
            let p = x % 8;
            sum[p] += diff;
            cnt[p] += 1;
        }
    }

    for y in 1..h {
        for x in 0..w {
            let a = (y - 1) * w + x;
            let b = y * w + x;
            if buf.alpha[a] == 0 || buf.alpha[b] == 0 {
                continue;
            }
            let diff = (buf.oklab[a].l - buf.oklab[b].l).abs() as f64;
            let p = y % 8;
            sum[p] += diff;
            cnt[p] += 1;
        }
    }

    let mut means = [0.0f64; 8];
    for i in 0..8 {
        if cnt[i] == 0 {
            return 1.0;
        }
        means[i] = sum[i] / cnt[i] as f64;
    }

    // Require phase 0 to stand above both immediate neighbors to reject smooth edge drift.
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
///
/// Clean sharp PNG step edges are monotonic and never overshoot the local min/max
/// range, whereas JPEG Gibbs ringing creates dark/bright fringes adjacent to edges.
fn measure_ringing(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 5 || h < 5 {
        return 0.0;
    }

    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    for y in 2..(h - 2) {
        for x in 2..(w - 2) {
            let idx = y * w + x;
            if buf.alpha[idx] < 200 {
                continue;
            }
            let c = buf.oklab[idx].l;
            let l1 = buf.oklab[idx - 1].l;
            let r1 = buf.oklab[idx + 1].l;
            let min_nb = l1.min(r1);
            let max_nb = l1.max(r1);
            let overshoot = (min_nb - c).max(c - max_nb).max(0.0);
            let edge_near = (buf.oklab[idx - 2].l - l1)
                .abs()
                .max((r1 - buf.oklab[idx + 2].l).abs());
            if edge_near > 0.14 && overshoot > 0.012 && overshoot < 0.12 {
                sum += overshoot as f64;
            }
            cnt += 1;
        }
    }

    if cnt == 0 {
        return 0.0;
    }
    (sum / cnt as f64).clamp(0.0, 1.0) as f32
}

/// Estimate the fraction of strong edge pixels lying collinearly between neighbor colors.
fn measure_aa_edge_ratio(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return 0.0;
    }

    let mut edge_cnt = 0u64;
    let mut aa_cnt = 0u64;

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if buf.alpha[idx] < 240 {
                continue;
            }
            let left = buf.oklab[idx - 1];
            let right = buf.oklab[idx + 1];
            let cur = buf.oklab[idx];
            let span = left.dist(right);
            if span <= 0.08 {
                continue;
            }
            edge_cnt += 1;
            let d_l = cur.dist(left);
            let d_r = cur.dist(right);
            if d_l > 0.012 && d_r > 0.012 && (d_l + d_r) <= span * 1.18 {
                aa_cnt += 1;
            }
        }
    }

    if edge_cnt == 0 {
        return 0.0;
    }
    (aa_cnt as f64 / edge_cnt as f64) as f32
}

/// Quantize into a coarse deterministic `BTreeSet` to gauge palette complexity & alpha usage.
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
            let lab = buf.oklab[i];
            let ql = (lab.l.clamp(0.0, 1.0) * 31.0) as u32;
            let qa = ((lab.a + 0.4).clamp(0.0, 0.8) / 0.8 * 31.0) as u32;
            let qb = ((lab.b + 0.4).clamp(0.0, 0.8) / 0.8 * 31.0) as u32;
            seen.insert((ql << 10) | (qa << 5) | qb);
        }
    }

    let sampled = opaque_cnt.div_ceil(stride as u64).max(1);
    let unique_ratio = (seen.len() as f64 / sampled as f64).clamp(0.0, 1.0) as f32;
    let has_transparency = transparent_cnt > 0;
    let semi_ratio = (semi_cnt as f64 / total as f64) as f32;
    (unique_ratio, has_transparency, semi_ratio)
}

/// Detect narrow 1-2 px contrasting ridges/valleys to guard typography during cleanup.
fn build_stroke_mask(buf: &WorkingBuffer) -> Vec<bool> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut mask = vec![false; buf.len()];
    if w < 3 || h < 3 {
        return mask;
    }

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if buf.alpha[idx] == 0 {
                continue;
            }
            let c = buf.oklab[idx];
            let dl_h = c.dist(buf.oklab[idx - 1]);
            let dr_h = c.dist(buf.oklab[idx + 1]);
            let end_h = buf.oklab[idx - 1].dist(buf.oklab[idx + 1]);
            let ridge_h = dl_h > 0.14 && dr_h > 0.14 && end_h < dl_h.min(dr_h) * 0.65;

            let du_v = c.dist(buf.oklab[idx - w]);
            let dd_v = c.dist(buf.oklab[idx + w]);
            let end_v = buf.oklab[idx - w].dist(buf.oklab[idx + w]);
            let ridge_v = du_v > 0.14 && dd_v > 0.14 && end_v < du_v.min(dd_v) * 0.65;

            if ridge_h || ridge_v {
                mask[idx] = true;
            }
        }
    }

    mask
}

/// Classify image category from objective perceptual diagnostics.
fn classify_mode(
    unique_color_ratio: f32,
    aa_edge_ratio: f32,
    jpeg_block_score: f32,
    ringing_score: f32,
) -> ColorMode {
    if unique_color_ratio >= 0.36 {
        return ColorMode::Photo;
    }
    if aa_edge_ratio >= 0.22 || jpeg_block_score >= 1.18 || ringing_score >= 0.008 {
        return ColorMode::LogoAa;
    }
    ColorMode::Logo
}
