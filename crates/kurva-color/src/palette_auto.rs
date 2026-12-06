//! Auto-K natural palette cardinality discovery via Oklab distortion elbow.

use crate::palette::{furthest_point_init, is_perceptual_duplicate, nearest_centroid};
use crate::region::{dist_sq_oklab, PureRegion};

/// Maximum candidate count explored during Auto-K discovery.
pub(crate) const AUTO_K_CEILING: usize = 48;

/// Mean weighted distortion floor below which Auto-K stops splitting.
const AUTO_STOP_DISTORTION_SQ: f32 = 0.00016;

/// Minimum relative distortion drop `(D(k-1) - D(k)) / D(k-1)` required to justify adding a color.
const AUTO_ELBOW_MIN_GAIN: f32 = 0.14;

/// Maximum per-region error tolerated before Auto-K rescues a high-contrast small feature.
const HIGH_CONTRAST_RESCUE_SQ: f32 = 0.018;

/// Discovers the natural palette cardinality via Oklab distortion elbow and feature rescue.
pub(crate) fn estimate_natural_k(regions: &[PureRegion], limit: usize) -> usize {
    let max_k = limit.min(regions.len()).max(1);
    if max_k == 1 {
        return 1;
    }

    let ordered = furthest_point_init(regions, max_k);
    let total_raw: usize = regions.iter().map(|r| r.pixel_count).sum();
    let w_cap = (total_raw as f64 * 0.25).max(1000.0);
    let min_rescue_px = (total_raw / 100_000).clamp(2, 8);
    let total_weight: f64 = regions
        .iter()
        .map(|r| (r.pixel_count as f64).min(w_cap) * f64::from(r.purity))
        .sum();
    if total_weight <= 0.0 {
        return 1;
    }

    let mut prev_dist = f64::INFINITY;
    let mut chosen_k = 1_usize;

    for k in 1..=ordered.len() {
        let prefix = &ordered[..k];
        let mut weighted_err = 0.0_f64;
        let mut max_pure_err = 0.0_f32;

        for r in regions {
            let nearest = prefix[nearest_centroid(r.mean_lab, prefix)];
            let d2 = dist_sq_oklab(r.mean_lab, nearest);
            let w = (r.pixel_count as f64).min(w_cap) * f64::from(r.purity);
            weighted_err += f64::from(d2) * w;
            let significant_feature =
                r.pixel_count >= min_rescue_px || (r.has_stroke && total_raw < 10_000);
            if significant_feature && d2 > max_pure_err {
                max_pure_err = d2;
            }
        }

        let mean_err = (weighted_err / total_weight) as f32;
        if k == 1 {
            prev_dist = f64::from(mean_err);
            chosen_k = 1;
            if mean_err <= AUTO_STOP_DISTORTION_SQ && max_pure_err <= HIGH_CONTRAST_RESCUE_SQ {
                break;
            }
            continue;
        }

        let gain = if prev_dist > 1e-9 {
            (prev_dist - f64::from(mean_err)) / prev_dist
        } else {
            0.0
        };
        if ordered[..k - 1]
            .iter()
            .any(|&c| is_perceptual_duplicate(c, ordered[k - 1]))
        {
            break;
        }

        if gain >= f64::from(AUTO_ELBOW_MIN_GAIN) || max_pure_err > HIGH_CONTRAST_RESCUE_SQ {
            chosen_k = k;
        } else if mean_err <= AUTO_STOP_DISTORTION_SQ {
            break;
        }

        prev_dist = f64::from(mean_err);
        if mean_err <= AUTO_STOP_DISTORTION_SQ && max_pure_err <= HIGH_CONTRAST_RESCUE_SQ {
            break;
        }
    }

    chosen_k.max(1)
}
