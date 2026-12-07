//! Micro-corner and typography chamfer preservation for PolyFit DP chains.

use kurva_types::{ColorRgb, GraphChain, Point2D, VectorGraph};

use crate::polyfit_corner::turning_angle_deg;

const MIN_CHAMFER_LEN: f64 = 1.8;
const MAX_CHAMFER_LEN: f64 = 24.0;
const MIN_CONTRAST_DELTA_L: f64 = 0.35;
const MIN_TURN_DEG: f64 = 35.0;

#[inline]
fn srgb_to_linear(c: u8) -> f64 {
    let v = f64::from(c) / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes perceptual Oklab luminance `L` in `[0.0, 1.0]` for an sRGB color.
pub(crate) fn oklab_luminance(rgb: ColorRgb) -> f64 {
    let r = srgb_to_linear(rgb.r);
    let g = srgb_to_linear(rgb.g);
    let b = srgb_to_linear(rgb.b);
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s
}

/// Computes the Oklab luminance contrast `|L_left - L_right|` across a `GraphChain`.
pub(crate) fn chain_oklab_contrast(graph: &VectorGraph, chain: &GraphChain) -> f64 {
    let fallback = graph.bg_color.unwrap_or(ColorRgb::new(255, 255, 255));
    let l_left = chain
        .left_region
        .and_then(|id| graph.regions.get(id))
        .map_or_else(|| oklab_luminance(fallback), |r| oklab_luminance(r.color));
    let l_right = chain
        .right_region
        .and_then(|id| graph.regions.get(id))
        .map_or_else(|| oklab_luminance(fallback), |r| oklab_luminance(r.color));
    (l_left - l_right).abs()
}

/// Detects short high-contrast chamfer/meander segments (`len >= 1.8 px`, `delta_L > 0.35`)
/// flanked by sharp turning angles (`> 35.0 deg`) and returns sorted vertex indices
/// to lock as explicit `LineLine` corners.
pub(crate) fn detect_locked_micro_corners(pts: &[Point2D<f64>], delta_l: f64) -> Vec<usize> {
    if !delta_l.is_finite() || delta_l <= MIN_CONTRAST_DELTA_L || pts.len() < 4 {
        return Vec::new();
    }

    let n = pts.len();
    let mut locked = Vec::new();
    for i in 1..(n - 2) {
        for step in 1..=2 {
            let j = i + step;
            if j >= n - 1 {
                break;
            }
            let seg_len = pts[i].distance(pts[j]);
            if !seg_len.is_finite() || !(MIN_CHAMFER_LEN..=MAX_CHAMFER_LEN).contains(&seg_len) {
                continue;
            }
            if step == 2 {
                // Ensure the intermediate point lies close to the chamfer chord.
                let mid_turn = turning_angle_deg(pts[i], pts[i + 1], pts[j]);
                if !mid_turn.is_finite() || mid_turn > 15.0 {
                    continue;
                }
            }
            let turn_i = turning_angle_deg(pts[i - 1], pts[i], pts[j]);
            let turn_j = turning_angle_deg(pts[i], pts[j], pts[j + 1]);
            if turn_i.is_finite()
                && turn_j.is_finite()
                && turn_i > MIN_TURN_DEG
                && turn_j > MIN_TURN_DEG
            {
                locked.push(i);
                locked.push(j);
            }
        }
    }
    locked.sort_unstable();
    locked.dedup();
    locked
}

/// Splits any anchor interval exceeding `max_subchain` vertices at the sharpest
/// local turning-angle vertices so PolyFit DP runs in bounded linear time.
pub(crate) fn split_bounded_anchors(
    pts: &[Point2D<f64>],
    anchors: &mut Vec<usize>,
    max_subchain: usize,
) {
    if max_subchain < 4 || anchors.len() < 2 || pts.len() <= max_subchain {
        return;
    }
    let mut extra = Vec::new();
    for w in anchors.windows(2) {
        let mut cur = w[0];
        let end = w[1];
        while end.saturating_sub(cur) > max_subchain {
            let lo = (cur + max_subchain / 2).min(end - 1);
            let hi = (cur + max_subchain).min(end - 1);
            let mut best = hi;
            let mut best_turn = -1.0_f64;
            for k in lo..=hi {
                if k > 0 && k + 1 < pts.len() {
                    let turn = turning_angle_deg(pts[k - 1], pts[k], pts[k + 1]);
                    if turn.is_finite() && turn > best_turn {
                        best_turn = turn;
                        best = k;
                    }
                }
            }
            extra.push(best);
            cur = best;
        }
    }
    if !extra.is_empty() {
        anchors.extend(extra);
        anchors.sort_unstable();
        anchors.dedup();
    }
}
