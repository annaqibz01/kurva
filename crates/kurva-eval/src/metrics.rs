//! Deterministic perceptual, geometric, and resource quality metrics.

use kurva_types::VectorPath;
use serde::{Deserialize, Serialize};

use crate::metrics_geom::{count_self_intersections, read_peak_rss_kib};
use crate::rasterizer::srgb_to_linear;
use crate::RgbaImage;

/// Complete 6-metric + resource evaluation for a single corpus test case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseMetrics {
    pub vis_rmse: f64,
    pub oklab_de95: f64,
    pub node_count: usize,
    pub segment_count: usize,
    pub svg_bytes: usize,
    pub self_intersections: usize,
    pub latency_ms: f64,
    pub peak_rss_kib: u64,
    #[serde(default)]
    pub pareto_5d: Option<crate::pareto_gate::ParetoMetrics5D>,
}

fn composite_over_white(px: [u8; 4]) -> [f64; 3] {
    let a = px[3] as f64 / 255.0;
    let inv = 1.0 - a;
    [
        px[0] as f64 * a + 255.0 * inv,
        px[1] as f64 * a + 255.0 * inv,
        px[2] as f64 * a + 255.0 * inv,
    ]
}

fn rgb_to_oklab(rgb: [f64; 3]) -> [f64; 3] {
    let r = srgb_to_linear(rgb[0].round().clamp(0.0, 255.0) as u8);
    let g = srgb_to_linear(rgb[1].round().clamp(0.0, 255.0) as u8);
    let b = srgb_to_linear(rgb[2].round().clamp(0.0, 255.0) as u8);

    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();

    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn oklab_delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}

fn build_active_edge_mask(reference: &RgbaImage, rendered: &RgbaImage) -> Vec<bool> {
    let w = reference.width;
    let h = reference.height;
    let total = w * h;
    let mut mask = vec![false; total];
    let mut has_transparency = false;

    for y in 0..h {
        for x in 0..w {
            let p = reference.get_pixel(x, y);
            let q = rendered.get_pixel(x, y);
            if p[3] < 255 {
                has_transparency = true;
            }
            if p[3] > 0 && p[3] < 255 || q[3] > 0 && q[3] < 255 {
                mask[y * w + x] = true;
            }
        }
    }

    let mut transitions = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = reference.get_pixel(x, y);
            let mut is_edge = false;
            if x + 1 < w {
                let r = reference.get_pixel(x + 1, y);
                if p.iter().zip(r.iter()).any(|(&a, &b)| a.abs_diff(b) > 2) {
                    is_edge = true;
                }
            }
            if !is_edge && y + 1 < h {
                let d = reference.get_pixel(x, y + 1);
                if p.iter().zip(d.iter()).any(|(&a, &b)| a.abs_diff(b) > 2) {
                    is_edge = true;
                }
            }
            if is_edge {
                transitions.push((x, y));
            }
        }
    }

    for (tx, ty) in transitions {
        let y0 = ty.saturating_sub(2);
        let y1 = (ty + 2).min(h.saturating_sub(1));
        let x0 = tx.saturating_sub(2);
        let x1 = (tx + 2).min(w.saturating_sub(1));
        for ny in y0..=y1 {
            for nx in x0..=x1 {
                mask[ny * w + nx] = true;
            }
        }
    }

    if has_transparency {
        for y in 0..h {
            for x in 0..w {
                if reference.get_pixel(x, y)[3] > 0 || rendered.get_pixel(x, y)[3] > 0 {
                    mask[y * w + x] = true;
                }
            }
        }
    }

    if !mask.iter().any(|&v| v) {
        mask.fill(true);
    }
    mask
}

/// Computes all perceptual, geometric, and resource metrics for one test case.
pub fn compute_metrics(
    reference: &RgbaImage,
    rendered: &RgbaImage,
    paths: &[VectorPath],
    svg_bytes: usize,
    latency_ms: f64,
) -> CaseMetrics {
    let w = reference.width.min(rendered.width);
    let h = reference.height.min(rendered.height);
    let mask = build_active_edge_mask(reference, rendered);

    let mut sq_err_sum = 0.0_f64;
    let mut de_values = Vec::new();
    let count = w * h;

    for y in 0..h {
        for x in 0..w {
            let r_rgb = composite_over_white(reference.get_pixel(x, y));
            let v_rgb = composite_over_white(rendered.get_pixel(x, y));
            for c in 0..3 {
                let d = r_rgb[c] - v_rgb[c];
                sq_err_sum += d * d;
            }
            if mask[y * w + x] {
                let lab_r = rgb_to_oklab(r_rgb);
                let lab_v = rgb_to_oklab(v_rgb);
                de_values.push(oklab_delta_e(lab_r, lab_v));
            }
        }
    }

    let vis_rmse = if count > 0 {
        (sq_err_sum / (3.0 * count as f64)).sqrt()
    } else {
        0.0
    };

    de_values.sort_by(|a, b| a.total_cmp(b));
    let oklab_de95 = if de_values.is_empty() {
        0.0
    } else {
        let idx = (((de_values.len() - 1) as f64) * 0.95).round() as usize;
        de_values[idx.min(de_values.len() - 1)]
    };

    let segment_count: usize = paths.iter().map(|p| p.segments.len()).sum();
    let node_count: usize = paths
        .iter()
        .map(|p| p.segments.len() + usize::from(!p.is_closed && !p.segments.is_empty()))
        .sum();
    let self_intersections = count_self_intersections(paths);
    let peak_rss_kib = read_peak_rss_kib();

    CaseMetrics {
        vis_rmse,
        oklab_de95,
        node_count,
        segment_count,
        svg_bytes,
        self_intersections,
        latency_ms,
        peak_rss_kib,
        pareto_5d: None,
    }
}
