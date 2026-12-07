//! Zero-allocation int8-quantized Tiny-MLP (`12 -> 24 -> 16 -> 4`) for perceptual
//! JPEG artifact, crisp logo, and thin typography profile classification.

use crate::tiny_mlp_profile_weights::{
    B1, B1_SCALE, B2, B2_SCALE, B3, B3_SCALE, W1, W1_SCALE, W2, W2_SCALE, W3, W3_SCALE,
};

const CONFIDENCE_THRESHOLD: f32 = 0.70;

/// Profile hint predicted by the Tiny-MLP classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileHint {
    NoisyJpegLogo,
    CrispLogoText,
    SmallTypography,
    Other,
}

pub use crate::tiny_mlp_profile_features::extract_profile_features;

/// Zero-allocation int8 quantized forward pass (`12 -> 24 -> 16 -> 4`) returning raw logits.
pub fn infer_profile_logits(features: &[f32; 12]) -> [f32; 4] {
    let mut h1 = [0.0f32; 24];
    for (i, h) in h1.iter_mut().enumerate() {
        let mut acc = (B1[i] as f32) * B1_SCALE;
        let row = &W1[i * 12..(i + 1) * 12];
        for j in 0..12 {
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
    let mut logits = [0.0f32; 4];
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

/// Predict profile hint with strict confidence gating (`>= 0.70`).
pub fn predict_profile_hint(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> Option<ProfileHint> {
    let feat = extract_profile_features(rgb_bytes, alpha, width, height);
    let logits = infer_profile_logits(&feat);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps = logits.map(|l| (l - max_l).exp());
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    let probs = exps.map(|e| e / sum);
    let (best_idx, best_p) = probs
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if !best_p.is_finite() || best_p < CONFIDENCE_THRESHOLD {
        return None;
    }
    match best_idx {
        0 => Some(ProfileHint::NoisyJpegLogo),
        1 => Some(ProfileHint::CrispLogoText),
        2 => Some(ProfileHint::SmallTypography),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tiny_mlp_profile_tests.rs"]
mod tests;
