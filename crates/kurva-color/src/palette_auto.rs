//! Auto-K natural palette cardinality discovery via Oklab distortion elbow.

use crate::palette::{furthest_point_init, nearest_centroid, MIN_PALETTE_DELTA_E_SQ};
use crate::region::{dist_sq_oklab, PureRegion};

/// Maximum candidate count explored during Auto-K discovery.
pub(crate) const AUTO_K_CEILING: usize = 48;

/// Mean weighted distortion floor below which Auto-K stops splitting.
const AUTO_STOP_DISTORTION_SQ: f32 = 0.00055;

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
    let total_weight: f64 = regions
        .iter()
        .map(|r| r.pixel_count as f64 * f64::from(r.purity))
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
            weighted_err += f64::from(d2) * r.pixel_count as f64 * f64::from(r.purity);
            if (r.has_stroke || r.pixel_count >= 2) && d2 > max_pure_err {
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
        let min_sep = ordered[..k - 1]
            .iter()
            .map(|&c| dist_sq_oklab(c, ordered[k - 1]))
            .fold(f32::INFINITY, f32::min);

        if min_sep < MIN_PALETTE_DELTA_E_SQ {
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
