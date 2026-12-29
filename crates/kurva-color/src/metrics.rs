//! Objective quality evaluation metrics for `kurva-color` outputs (`f64` precision).

use kurva_types::{ColorRgb, ImageDiagnostics, IndexedRaster, TRANSPARENT_INDEX};
use serde::{Deserialize, Serialize};

use crate::colorspace::{linear_to_oklab, linear_to_srgb_u8, srgb_to_linear_rgb, srgb_to_oklab};
use crate::island_cleanup::{count_sandwiched_speckles, extract_components};

/// Quantitative evaluation summary accompanying the diagnostic PNG contact sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorQualityReport {
    /// Mean perceptual Oklab Delta-E error across non-transparent pixels.
    pub oklab_de_mean: f64,
    /// Mean Oklab Delta-E strictly on interior pixels (all 4-neighbors share the same label).
    pub interior_de_mean: f64,
    /// Mean Oklab Delta-E strictly on boundary pixels (adjacent to a differing label).
    pub boundary_de_mean: f64,
    /// 95th percentile perceptual Oklab Delta-E error across non-transparent pixels.
    pub oklab_de_p95: f64,
    /// Global luminance SSIM approximation in `[-1.0, 1.0]`.
    pub ssim_luma: f64,
    /// Number of opaque palette entries emitted.
    pub palette_size: usize,
    /// Total number of 4-connected opaque regions (excludes translucent shadow layer).
    pub region_count: usize,
    /// Number of tiny connected components with area `<= 3` pixels.
    pub micro_island_count: usize,
    /// Number of boundary-sandwiched speckles (`area <= 24`, `>= 2` larger neighbors).
    pub speckle_count: usize,
    /// Number of pixels isolated in the translucent shadow layer.
    pub translucent_pixel_count: usize,
    /// Number of boundary unmixing samples recorded.
    pub unmix_count: usize,
    /// Number of smooth gradient candidates detected.
    pub gradient_count: usize,
    /// End-to-end processing runtime in milliseconds.
    pub elapsed_ms: f64,
    /// Diagnostics captured during the run, if present.
    pub diagnostics: Option<ImageDiagnostics>,
}

/// Reconstruct straight RGB pixels from `IndexedRaster`, preserving translucent shadow RGB
/// and applying linear-light unmixing weights on opaque boundary pixels.
pub fn reconstruct_rgb(raster: &IndexedRaster) -> Vec<ColorRgb> {
    let has_trans = !raster.translucent_mask.is_empty() && !raster.translucent_rgb.is_empty();
    let mut out: Vec<ColorRgb> = raster
        .indices
        .iter()
        .enumerate()
        .map(|(i, &idx)| {
            if has_trans && raster.translucent_mask[i] {
                raster.translucent_rgb[i]
            } else if idx == TRANSPARENT_INDEX {
                ColorRgb::default()
            } else {
                raster
                    .palette
                    .get(idx as usize)
                    .copied()
                    .unwrap_or_default()
            }
        })
        .collect();

    let w = raster.width as usize;
    for s in &raster.unmix_samples {
        let pos = s.y as usize * w + s.x as usize;
        if pos >= out.len() || (has_trans && raster.translucent_mask[pos]) {
            continue;
        }
        let Some(&c0) = raster.palette.get(s.primary as usize) else {
            continue;
        };
        let Some(&c1) = raster.palette.get(s.secondary as usize) else {
            continue;
        };
        let l0 = srgb_to_linear_rgb(c0);
        let l1 = srgb_to_linear_rgb(c1);
        let (mut r, mut g, mut b) = (
            l0[0] * s.w_primary + l1[0] * s.w_secondary,
            l0[1] * s.w_primary + l1[1] * s.w_secondary,
            l0[2] * s.w_primary + l1[2] * s.w_secondary,
        );
        if let Some(t_idx) = s.tertiary {
            if let Some(&c2) = raster.palette.get(t_idx as usize) {
                let l2 = srgb_to_linear_rgb(c2);
                r += l2[0] * s.w_tertiary;
                g += l2[1] * s.w_tertiary;
                b += l2[2] * s.w_tertiary;
            }
        }
        out[pos] = ColorRgb::new(
            linear_to_srgb_u8(r),
            linear_to_srgb_u8(g),
            linear_to_srgb_u8(b),
        );
    }

    out
}

/// Evaluate perceptual error (overall, interior, boundary), SSIM, fragmentation, and runtime.
pub fn evaluate_quality(
    original: &image::RgbaImage,
    raster: &IndexedRaster,
    elapsed_ms: f64,
) -> ColorQualityReport {
    let w = raster.width as usize;
    let h = raster.height as usize;
    let recon = reconstruct_rgb(raster);

    let mut errors = Vec::with_capacity(recon.len());
    let mut interior_sum = 0.0f64;
    let mut interior_cnt = 0u64;
    let mut boundary_sum = 0.0f64;
    let mut boundary_cnt = 0u64;
    let mut orig_l = Vec::with_capacity(recon.len());
    let mut rec_l = Vec::with_capacity(recon.len());

    for (i, px) in original.pixels().enumerate() {
        if px.0[3] == 0 {
            continue;
        }
        let orig_lab = srgb_to_oklab(ColorRgb::new(px.0[0], px.0[1], px.0[2]));
        let rec_lin = srgb_to_linear_rgb(recon[i]);
        let rec_lab = linear_to_oklab(rec_lin[0], rec_lin[1], rec_lin[2]);
        let de = orig_lab.dist(rec_lab) as f64;
        if de.is_finite() {
            errors.push(de);
            if is_boundary_4n(i % w, i / w, w, h, &raster.indices) {
                boundary_sum += de;
                boundary_cnt += 1;
            } else {
                interior_sum += de;
                interior_cnt += 1;
            }
        }
        orig_l.push(orig_lab.l as f64);
        rec_l.push(rec_lab.l as f64);
    }

    errors.sort_by(|a, b| a.total_cmp(b));
    let oklab_de_mean = mean_slice(&errors);
    let oklab_de_p95 = percentile(&errors, 0.95);
    let interior_de_mean = if interior_cnt == 0 {
        0.0
    } else {
        interior_sum / interior_cnt as f64
    };
    let boundary_de_mean = if boundary_cnt == 0 {
        0.0
    } else {
        boundary_sum / boundary_cnt as f64
    };

    let ssim_luma = compute_global_ssim(&orig_l, &rec_l);
    let regions = extract_components(raster.width, raster.height, &raster.indices);
    let micro_island_count = regions.iter().filter(|r| r.pixels.len() <= 3).count();
    let speckle_count =
        count_sandwiched_speckles(raster.width, raster.height, &raster.indices, 24, 4);
    let translucent_pixel_count = raster.translucent_mask.iter().filter(|&&m| m).count();

    ColorQualityReport {
        oklab_de_mean,
        interior_de_mean,
        boundary_de_mean,
        oklab_de_p95,
        ssim_luma,
        palette_size: raster.palette.len(),
        region_count: regions.len(),
        micro_island_count,
        speckle_count,
        translucent_pixel_count,
        unmix_count: raster.unmix_samples.len(),
        gradient_count: raster.gradient_candidates.len(),
        elapsed_ms,
        diagnostics: raster.diagnostics.clone(),
    }
}

#[inline]
fn is_boundary_4n(x: usize, y: usize, w: usize, h: usize, indices: &[u8]) -> bool {
    let cur = indices[y * w + x];
    (x > 0 && indices[y * w + x - 1] != cur)
        || (x + 1 < w && indices[y * w + x + 1] != cur)
        || (y > 0 && indices[(y - 1) * w + x] != cur)
        || (y + 1 < h && indices[(y + 1) * w + x] != cur)
}

#[inline]
fn mean_slice(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

#[inline]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        0.0
    } else {
        let idx = ((sorted.len() as f64 * p).floor() as usize).min(sorted.len() - 1);
        sorted[idx]
    }
}

fn compute_global_ssim(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n == 0 || n != y.len() {
        return 1.0;
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let (mut vx, mut vy, mut cxy) = (0.0f64, 0.0f64, 0.0f64);
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        vx += dx * dx;
        vy += dy * dy;
        cxy += dx * dy;
    }
    vx /= nf;
    vy /= nf;
    cxy /= nf;
    let c1 = 0.01 * 0.01;
    let c2 = 0.03 * 0.03;
    let num = (2.0 * mx * my + c1) * (2.0 * cxy + c2);
    let den = (mx * mx + my * my + c1) * (vx + vy + c2);
    if den.abs() < 1e-12 {
        1.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}
