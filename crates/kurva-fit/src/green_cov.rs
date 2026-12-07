//! Analytical narrow-band Green's Theorem coverage evaluator and Oklab residual scorer.

use kurva_types::{BezierSegment, ColorRgb, IndexedRaster, VectorGraph};

use crate::green_clip::{accumulate_segment_window, flatten_cubic};

/// Precomputed target image in Oklab space.
pub(crate) struct OklabImage {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) target_lab: Vec<[f64; 3]>,
}

impl OklabImage {
    pub(crate) fn from_inputs(raster: &IndexedRaster, source_rgb: Option<&[u8]>) -> Self {
        let (w, h) = (raster.width, raster.height);
        let n = w.saturating_mul(h);
        let mut target_lab = vec![[0.0; 3]; n];
        if let Some(bytes) = source_rgb {
            let stride = if bytes.len() == n.saturating_mul(4) {
                4
            } else if bytes.len() == n.saturating_mul(3) {
                3
            } else {
                0
            };
            if stride > 0 {
                for (i, px) in bytes.chunks_exact(stride).enumerate() {
                    target_lab[i] = srgb_u8_to_oklab(px[0], px[1], px[2]);
                }
                return Self {
                    width: w,
                    height: h,
                    target_lab,
                };
            }
        }
        for (i, &cid) in raster.indices.iter().take(n).enumerate() {
            let c = raster
                .palette
                .get(cid as usize)
                .copied()
                .unwrap_or(ColorRgb::new(0, 0, 0));
            target_lab[i] = srgb_u8_to_oklab(c.r, c.g, c.b);
        }
        Self {
            width: w,
            height: h,
            target_lab,
        }
    }
}

/// Compute full-image analytical Green's Theorem coverage per region and return
/// `(vis_rmse, max_oklab_residual)` against `target`.
pub(crate) fn evaluate_graph_visual_error(graph: &VectorGraph, target: &OklabImage) -> (f64, f64) {
    let w = target.width;
    let h = target.height;
    let n = w.saturating_mul(h);
    if n == 0 || graph.regions.is_empty() {
        return (0.0, 0.0);
    }

    let mut flat_cache = Vec::new();
    let mut region_cov = vec![0.0_f64; n];
    let mut acc_lin = vec![[0.0_f64; 3]; n];
    let mut acc_w = vec![0.0_f64; n];

    for region in &graph.regions {
        region_cov.fill(0.0);
        let sign = if region.signed_area < 0.0 { -1.0 } else { 1.0 };
        for dref in &region.outer {
            accumulate_chain_segs(
                &graph.chains[dref.chain_id].segments,
                dref.reversed,
                sign,
                w,
                h,
                &mut flat_cache,
                &mut region_cov,
            );
        }
        for hole in &region.holes {
            for dref in hole {
                accumulate_chain_segs(
                    &graph.chains[dref.chain_id].segments,
                    dref.reversed,
                    sign,
                    w,
                    h,
                    &mut flat_cache,
                    &mut region_cov,
                );
            }
        }
        let lin = rgb_to_linear(region.color);
        for i in 0..n {
            let c = region_cov[i].clamp(0.0, 1.0);
            if c > 1.0e-9 {
                acc_lin[i][0] += c * lin[0];
                acc_lin[i][1] += c * lin[1];
                acc_lin[i][2] += c * lin[2];
                acc_w[i] += c;
            }
        }
    }

    let mut sse = 0.0;
    let mut max_res = 0.0_f64;
    for i in 0..n {
        let inv = if acc_w[i] > 1.0 { 1.0 / acc_w[i] } else { 1.0 };
        let pred = linear_rgb_to_oklab([
            acc_lin[i][0] * inv,
            acc_lin[i][1] * inv,
            acc_lin[i][2] * inv,
        ]);
        let tgt = target.target_lab[i];
        let de_sq =
            (pred[0] - tgt[0]).powi(2) + (pred[1] - tgt[1]).powi(2) + (pred[2] - tgt[2]).powi(2);
        if de_sq.is_finite() {
            sse += de_sq;
            max_res = max_res.max(de_sq.sqrt());
        }
    }
    let rmse = (sse / n as f64).sqrt();
    (rmse, max_res)
}

/// Evaluate local Oklab squared error in a narrow-band window `(x0..x1, y0..y1)`
/// around a shared boundary between `left_lin` and `right_lin` when `segs` are
/// replaced by `trial_segs` (using exact Green's Theorem coverage delta).
#[allow(clippy::too_many_arguments)]
pub(crate) fn narrow_band_window_loss(
    old_segs: &[BezierSegment],
    new_segs: &[BezierSegment],
    left_lin: [f64; 3],
    right_lin: [f64; 3],
    base_cov_left: &[f64],
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    target: &OklabImage,
) -> f64 {
    let wn = win_w * win_h;
    if wn == 0 {
        return 0.0;
    }
    let mut delta = vec![0.0_f64; wn];
    let mut flat = Vec::new();
    for seg in new_segs {
        flat.clear();
        flatten_cubic(seg, &mut flat);
        for &(a, b) in &flat {
            accumulate_segment_window(a, b, x0, y0, win_w, win_h, &mut delta);
        }
    }
    for seg in old_segs {
        flat.clear();
        flatten_cubic(seg, &mut flat);
        for &(a, b) in &flat {
            accumulate_segment_window(b, a, x0, y0, win_w, win_h, &mut delta);
        }
    }

    let mut loss = 0.0;
    for wy in 0..win_h {
        let py = y0 + wy;
        for wx in 0..win_w {
            let px = x0 + wx;
            let w_idx = wy * win_w + wx;
            let cov_l = (base_cov_left[w_idx] - delta[w_idx]).clamp(0.0, 1.0);
            let cov_r = 1.0 - cov_l;
            let pred = linear_rgb_to_oklab([
                cov_l * left_lin[0] + cov_r * right_lin[0],
                cov_l * left_lin[1] + cov_r * right_lin[1],
                cov_l * left_lin[2] + cov_r * right_lin[2],
            ]);
            let tgt = target.target_lab[py * target.width + px];
            let d = (pred[0] - tgt[0]).powi(2)
                + (pred[1] - tgt[1]).powi(2)
                + (pred[2] - tgt[2]).powi(2);
            if d.is_finite() {
                loss += d;
            }
        }
    }
    loss
}

fn accumulate_chain_segs(
    segs: &[BezierSegment],
    reversed: bool,
    sign: f64,
    w: usize,
    h: usize,
    flat: &mut Vec<(kurva_types::Point2D<f64>, kurva_types::Point2D<f64>)>,
    cov: &mut [f64],
) {
    for seg in segs {
        flat.clear();
        flatten_cubic(seg, flat);
        for &(a, b) in flat.iter() {
            let (p, q) = if (reversed && sign > 0.0) || (!reversed && sign < 0.0) {
                (b, a)
            } else {
                (a, b)
            };
            accumulate_segment_window(p, q, 0, 0, w, h, cov);
        }
    }
}

pub(crate) fn rgb_to_linear(c: ColorRgb) -> [f64; 3] {
    [srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b)]
}

fn srgb_to_lin(u: u8) -> f64 {
    let x = f64::from(u) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_u8_to_oklab(r: u8, g: u8, b: u8) -> [f64; 3] {
    linear_rgb_to_oklab([srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b)])
}

pub(crate) fn linear_rgb_to_oklab(rgb: [f64; 3]) -> [f64; 3] {
    let [r, g, b] = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// Evaluate blended Oklab color and its exact derivative with respect to `cov_l`.
pub(crate) fn oklab_and_dcov(
    cov_l: f64,
    left_lin: [f64; 3],
    right_lin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let c = cov_l.clamp(0.0, 1.0);
    let r = (c * left_lin[0] + (1.0 - c) * right_lin[0]).max(0.0);
    let g = (c * left_lin[1] + (1.0 - c) * right_lin[1]).max(0.0);
    let b = (c * left_lin[2] + (1.0 - c) * right_lin[2]).max(0.0);
    let ll = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let mm = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let ss = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    let lab = [
        0.2104542553 * ll + 0.7936177850 * mm - 0.0040720468 * ss,
        1.9779984951 * ll - 2.4285922050 * mm + 0.4505937099 * ss,
        0.0259040371 * ll + 0.7827717662 * mm - 0.8086757660 * ss,
    ];
    if cov_l <= 0.0 || cov_l >= 1.0 {
        return (lab, [0.0; 3]);
    }
    let [dr, dg, db] = [
        left_lin[0] - right_lin[0],
        left_lin[1] - right_lin[1],
        left_lin[2] - right_lin[2],
    ];
    let dl = if ll > 1.0e-6 {
        (0.4122214708 * dr + 0.5363325363 * dg + 0.0514459929 * db) / (3.0 * ll * ll)
    } else {
        0.0
    };
    let dm = if mm > 1.0e-6 {
        (0.2119034982 * dr + 0.6806995451 * dg + 0.1073969566 * db) / (3.0 * mm * mm)
    } else {
        0.0
    };
    let ds = if ss > 1.0e-6 {
        (0.0883024619 * dr + 0.2817188376 * dg + 0.6299787005 * db) / (3.0 * ss * ss)
    } else {
        0.0
    };
    let dlab = [
        0.2104542553 * dl + 0.7936177850 * dm - 0.0040720468 * ds,
        1.9779984951 * dl - 2.4285922050 * dm + 0.4505937099 * ds,
        0.0259040371 * dl + 0.7827717662 * dm - 0.8086757660 * ds,
    ];
    (lab, dlab)
}
