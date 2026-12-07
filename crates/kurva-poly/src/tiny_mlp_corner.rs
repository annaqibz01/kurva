//! Zero-allocation int8-quantized Tiny-MLP (`10 -> 24 -> 16 -> 3`) for PolyFit 3-way corner
//! classification (`SingleCurve`, `LineLine`, `CurveLine`) with exact reversal equivariance.

use kurva_types::Point2D;

use crate::polyfit_corner::CornerClass;
use crate::tiny_mlp_corner_weights::{
    B1, B1_SCALE, B2, B2_SCALE, B3, B3_SCALE, W1, W1_SCALE, W2, W2_SCALE, W3, W3_SCALE,
};

const CONFIDENCE_THRESHOLD: f32 = 0.70;
const EPS_LEN: f64 = 1.0e-6;

/// Sanitize a floating-point value to a finite `f32` clamped to `[lo, hi]`.
#[inline]
fn sanitize(val: f64, lo: f32, hi: f32) -> f32 {
    if val.is_finite() {
        (val as f32).clamp(lo, hi)
    } else {
        0.0
    }
}

#[inline]
fn seg_len(a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let d = (dx * dx + dy * dy).sqrt();
    if d.is_finite() {
        d
    } else {
        0.0
    }
}

#[inline]
fn turning_angle_rad(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    let ux = b.x - a.x;
    let uy = b.y - a.y;
    let vx = c.x - b.x;
    let vy = c.y - b.y;
    let lu = (ux * ux + uy * uy).sqrt();
    let lv = (vx * vx + vy * vy).sqrt();
    if lu <= 1.0e-9 || lv <= 1.0e-9 || !lu.is_finite() || !lv.is_finite() {
        return 0.0;
    }
    let dot = ((ux * vx + uy * vy) / (lu * lv)).clamp(-1.0, 1.0);
    dot.acos()
}

/// Extract 10 scale- and rotation-invariant geometric features for a 5-vertex neighborhood.
pub fn extract_corner_features(
    prev2: Point2D<f64>,
    prev1: Point2D<f64>,
    curr: Point2D<f64>,
    next1: Point2D<f64>,
    next2: Point2D<f64>,
    local_clearance: f64,
) -> [f32; 10] {
    let pi = std::f64::consts::PI;
    let theta_curr = turning_angle_rad(prev1, curr, next1);
    let theta_prev = turning_angle_rad(prev2, prev1, curr);
    let theta_next = turning_angle_rad(curr, next1, next2);

    let l01 = seg_len(prev2, prev1);
    let len_in = seg_len(prev1, curr);
    let len_out = seg_len(curr, next1);
    let l34 = seg_len(next1, next2);
    let avg_len = 0.25 * (l01 + len_in + len_out + l34);

    // Scale-invariant discrete curvatures normalized by local neighborhood scale.
    let kappa_in = (theta_prev * avg_len) / (0.5 * (l01 + len_in) + EPS_LEN);
    let kappa_out = (theta_next * avg_len) / (0.5 * (len_out + l34) + EPS_LEN);
    let kappa_contrast = (kappa_in - kappa_out).abs() / (kappa_in.abs() + kappa_out.abs() + 1.0e-3);

    let chord_in = seg_len(prev2, curr);
    let straight_in = chord_in / (l01 + len_in + EPS_LEN);
    let chord_out = seg_len(curr, next2);
    let straight_out = chord_out / (len_out + l34 + EPS_LEN);

    let log_len_ratio = if len_in <= 1.0e-9 && len_out <= 1.0e-9 {
        0.0
    } else {
        ((len_in + EPS_LEN) / (len_out + EPS_LEN)).ln().tanh()
    };

    let clear = if local_clearance.is_finite() && local_clearance >= 0.0 {
        local_clearance
    } else {
        0.0
    };
    let clearance_ratio = (clear / (0.5 * (len_in + len_out) + EPS_LEN)).clamp(0.0, 2.0) * 0.5;

    let angle_in = (curr.y - prev1.y).atan2(curr.x - prev1.x);
    let angle_out = (next1.y - curr.y).atan2(next1.x - curr.x);
    let align_in = if len_in > 1.0e-9 {
        (4.0 * angle_in).cos()
    } else {
        0.0
    };
    let align_out = if len_out > 1.0e-9 {
        (4.0 * angle_out).cos()
    } else {
        0.0
    };
    let axial_align = align_in.max(align_out);

    let symmetry = 1.0 - ((theta_prev - theta_next).abs() / pi);

    [
        sanitize(theta_curr / pi, 0.0, 1.0),
        sanitize(theta_prev / pi, 0.0, 1.0),
        sanitize(theta_next / pi, 0.0, 1.0),
        sanitize(kappa_contrast, 0.0, 1.0),
        sanitize(straight_in, 0.0, 1.0),
        sanitize(straight_out, 0.0, 1.0),
        sanitize(log_len_ratio, -1.0, 1.0),
        sanitize(clearance_ratio, 0.0, 1.0),
        sanitize(axial_align, -1.0, 1.0),
        sanitize(symmetry, 0.0, 1.0),
    ]
}

/// Zero-allocation int8 quantized forward pass (`10 -> 24 -> 16 -> 3`) returning raw logits.
pub fn infer_corner_logits(features: &[f32; 10]) -> [f32; 3] {
    let mut h1 = [0.0f32; 24];
    for (i, h) in h1.iter_mut().enumerate() {
        let mut acc = (B1[i] as f32) * B1_SCALE;
        let row = &W1[i * 10..(i + 1) * 10];
        for j in 0..10 {
            acc += (row[j] as f32) * W1_SCALE * features[j];
        }
        *h = if acc > 0.0 { acc } else { 0.0 };
    }

    let mut h2 = [0.0f32; 16];
    for (i, h) in h2.iter_mut().enumerate() {
        let mut acc = (B2[i] as f32) * B2_SCALE;
        let row = &W2[i * 24..(i + 1) * 24];
        for j in 0..24 {
            acc += (row[j] as f32) * W2_SCALE * h1[j];
        }
        *h = if acc > 0.0 { acc } else { 0.0 };
    }

    let mut logits = [0.0f32; 3];
    for (i, out) in logits.iter_mut().enumerate() {
        let mut acc = (B3[i] as f32) * B3_SCALE;
        let row = &W3[i * 16..(i + 1) * 16];
        for j in 0..16 {
            acc += (row[j] as f32) * W3_SCALE * h2[j];
        }
        *out = if acc.is_finite() { acc } else { 0.0 };
    }
    logits
}

/// Predict 3-way corner class with exact reversal equivariance and confidence gating (`>= 0.70`).
pub(crate) fn predict_corner_class(
    prev2: Point2D<f64>,
    prev1: Point2D<f64>,
    curr: Point2D<f64>,
    next1: Point2D<f64>,
    next2: Point2D<f64>,
    local_clearance: f64,
) -> Option<CornerClass> {
    let f_fwd = extract_corner_features(prev2, prev1, curr, next1, next2, local_clearance);
    let f_rev = extract_corner_features(next2, next1, curr, prev1, prev2, local_clearance);
    let l_fwd = infer_corner_logits(&f_fwd);
    let l_rev = infer_corner_logits(&f_rev);

    let logits = [
        0.5 * (l_fwd[0] + l_rev[0]),
        0.5 * (l_fwd[1] + l_rev[1]),
        0.5 * (l_fwd[2] + l_rev[2]),
    ];

    let max_l = logits[0].max(logits[1]).max(logits[2]);
    let mut probs = [
        (logits[0] - max_l).exp(),
        (logits[1] - max_l).exp(),
        (logits[2] - max_l).exp(),
    ];
    let sum = probs[0] + probs[1] + probs[2];
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    probs[0] /= sum;
    probs[1] /= sum;
    probs[2] /= sum;

    let (best_idx, best_p) = probs
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))?;

    if !best_p.is_finite() || best_p < CONFIDENCE_THRESHOLD {
        return None;
    }
    match best_idx {
        0 => Some(CornerClass::SingleCurve),
        1 => Some(CornerClass::LineLine),
        2 => Some(CornerClass::CurveLine),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tiny_mlp_corner_tests.rs"]
mod tests;
