//! Objective quality evaluation metrics for `kurva-color` outputs (`f64` precision).

use kurva_types::{ColorRgb, ImageDiagnostics, IndexedRaster, TRANSPARENT_INDEX};
use serde::{Deserialize, Serialize};

use crate::colorspace::{linear_to_oklab, linear_to_srgb_u8, srgb_to_linear_rgb, srgb_to_oklab};
use crate::island_cleanup::extract_components;

/// Quantitative evaluation summary accompanying the diagnostic PNG contact sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorQualityReport {
    /// Mean perceptual Oklab Delta-E error across opaque pixels.
    pub oklab_de_mean: f64,
    /// 95th percentile perceptual Oklab Delta-E error across opaque pixels.
    pub oklab_de_p95: f64,
    /// Global luminance SSIM approximation in `[-1.0, 1.0]`.
    pub ssim_luma: f64,
    /// Number of opaque palette entries emitted.
    pub palette_size: usize,
    /// Total number of 4-connected opaque regions.
    pub region_count: usize,
    /// Number of tiny connected components with area `<= 3` pixels.
    pub micro_island_count: usize,
    /// Number of boundary unmixing samples recorded.
    pub unmix_count: usize,
    /// Number of smooth gradient candidates detected.
    pub gradient_count: usize,
    /// End-to-end processing runtime in milliseconds.
    pub elapsed_ms: f64,
    /// Diagnostics captured during the run, if present.
    pub diagnostics: Option<ImageDiagnostics>,
}

/// Reconstruct straight RGB pixels from `IndexedRaster` applying linear-light unmixing weights.
pub fn reconstruct_rgb(raster: &IndexedRaster) -> Vec<ColorRgb> {
    let mut out: Vec<ColorRgb> = raster
        .indices
        .iter()
        .map(|&idx| {
            if idx == TRANSPARENT_INDEX {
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
        if pos >= out.len() {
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

/// Evaluate perceptual error, SSIM, region fragmentation, and runtime metrics.
pub fn evaluate_quality(
    original: &image::RgbaImage,
    raster: &IndexedRaster,
    elapsed_ms: f64,
) -> ColorQualityReport {
    let recon = reconstruct_rgb(raster);
    let mut errors = Vec::with_capacity(recon.len());
    let mut orig_l = Vec::with_capacity(recon.len());
    let mut rec_l = Vec::with_capacity(recon.len());

    for (i, px) in original.pixels().enumerate() {
        if px.0[3] == 0 {
            continue;
        }
        let orig_rgb = ColorRgb::new(px.0[0], px.0[1], px.0[2]);
        let orig_lab = srgb_to_oklab(orig_rgb);
        let rec_lin = srgb_to_linear_rgb(recon[i]);
        let rec_lab = linear_to_oklab(rec_lin[0], rec_lin[1], rec_lin[2]);
        let de = orig_lab.dist(rec_lab) as f64;
        if de.is_finite() {
            errors.push(de);
        }
        orig_l.push(orig_lab.l as f64);
        rec_l.push(rec_lab.l as f64);
    }

    errors.sort_by(|a, b| a.total_cmp(b));
    let oklab_de_mean = if errors.is_empty() {
        0.0
    } else {
        errors.iter().sum::<f64>() / errors.len() as f64
    };
    let oklab_de_p95 = if errors.is_empty() {
        0.0
    } else {
        let idx = ((errors.len() as f64 * 0.95).floor() as usize).min(errors.len() - 1);
        errors[idx]
    };

    let ssim_luma = compute_global_ssim(&orig_l, &rec_l);
    let regions = extract_components(raster.width, raster.height, &raster.indices);
    let micro_island_count = regions.iter().filter(|r| r.pixels.len() <= 3).count();

    ColorQualityReport {
        oklab_de_mean,
        oklab_de_p95,
        ssim_luma,
        palette_size: raster.palette.len(),
        region_count: regions.len(),
        micro_island_count,
        unmix_count: raster.unmix_samples.len(),
        gradient_count: raster.gradient_candidates.len(),
        elapsed_ms,
        diagnostics: raster.diagnostics.clone(),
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
