//! Hardware-adaptive `KMLP` v1 (`64 -> 512 -> 1024 -> 768 -> 512 -> 6`) profile classifier
//! with `estimated_qf` and `adaptive_mvc_lambda` continuous heads.

use std::sync::LazyLock;

use crate::kmlp_gemm::{forward_batch, temperature_softmax};
use crate::kmlp_loader::{load_env_or_embedded, KmlpError, KmlpModel, KmlpModelKind};
use crate::profile_features::PROFILE_SCHEMA_HASH;

pub use crate::profile_features::{
    extract_profile_64 as extract_profile_features, PROFILE_FEATURE_NAMES,
    PROFILE_SCHEMA_HASH as SCHEMA_HASH,
};

const CONFIDENCE_THRESHOLD: f32 = 0.70;
const EMBEDDED_PROFILE_BIN: &[u8] = include_bytes!("../assets/profile_mlp.bin");

static DEFAULT_PROFILE_MODEL: LazyLock<Result<KmlpModel, KmlpError>> = LazyLock::new(|| {
    KmlpModel::from_bytes(
        EMBEDDED_PROFILE_BIN,
        KmlpModelKind::Profile,
        PROFILE_SCHEMA_HASH,
    )
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileClass {
    FlatVector,
    TypographyMicro,
    GradientArtwork,
    PhotoVector,
}

/// Backward-compatible profile hint consumed by `analyze` and `profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileHint {
    NoisyJpegLogo,
    CrispLogoText,
    SmallTypography,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileInference {
    pub class_probs: [f32; 4],
    pub best_class: Option<ProfileClass>,
    pub estimated_qf: f32,
    pub adaptive_mvc_lambda: f32,
}

/// Load the active Profile `KMLP` model (honoring `KURVA_PROFILE_MLP_PATH` override if set).
pub fn load_profile_model() -> Result<KmlpModel, KmlpError> {
    if std::env::var_os("KURVA_PROFILE_MLP_PATH").is_some_and(|v| !v.is_empty()) {
        return load_env_or_embedded(
            "KURVA_PROFILE_MLP_PATH",
            EMBEDDED_PROFILE_BIN,
            KmlpModelKind::Profile,
            PROFILE_SCHEMA_HASH,
        );
    }
    match &*DEFAULT_PROFILE_MODEL {
        Ok(m) => Ok(m.clone()),
        Err(_) => KmlpModel::from_bytes(
            EMBEDDED_PROFILE_BIN,
            KmlpModelKind::Profile,
            PROFILE_SCHEMA_HASH,
        ),
    }
}

/// Run inference on a 64-feature vector with a specific `KmlpModel`, returning 6 raw outputs.
pub fn infer_profile_logits_with_model(model: &KmlpModel, features: &[f32; 64]) -> [f32; 6] {
    let out = forward_batch(model, features, 1);
    if out.len() == 6 {
        [out[0], out[1], out[2], out[3], out[4], out[5]]
    } else {
        [0.0; 6]
    }
}

/// Run inference on a 64-feature vector using the active Profile `KMLP` v1 model.
pub fn infer_profile_logits(features: &[f32; 64]) -> [f32; 6] {
    let Ok(model) = load_profile_model() else {
        return [0.0; 6];
    };
    infer_profile_logits_with_model(&model, features)
}

/// Run full Profile inference returning 4 class probabilities, `estimated_qf`, and `adaptive_mvc_lambda`.
pub fn infer_profile_full(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> ProfileInference {
    let feat = extract_profile_features(rgb_bytes, alpha, width, height);
    let Ok(model) = load_profile_model() else {
        return ProfileInference {
            class_probs: [0.25; 4],
            best_class: None,
            estimated_qf: 1.0,
            adaptive_mvc_lambda: 0.25,
        };
    };
    let raw = infer_profile_logits_with_model(&model, &feat);
    let mut probs = [0.0f32; 4];
    let best_class = if temperature_softmax(&raw[..4], model.temperature, &mut probs) {
        probs
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .and_then(|(idx, p)| {
                (p.is_finite() && p >= CONFIDENCE_THRESHOLD).then_some(match idx {
                    0 => ProfileClass::FlatVector,
                    1 => ProfileClass::TypographyMicro,
                    2 => ProfileClass::GradientArtwork,
                    _ => ProfileClass::PhotoVector,
                })
            })
    } else {
        probs = [0.25; 4];
        None
    };
    let estimated_qf = if raw[4].is_finite() {
        raw[4].clamp(0.0, 1.0)
    } else {
        1.0
    };
    let adaptive_mvc_lambda = if raw[5].is_finite() {
        raw[5].clamp(0.0, 10.0)
    } else {
        0.25
    };
    ProfileInference {
        class_probs: probs,
        best_class,
        estimated_qf,
        adaptive_mvc_lambda,
    }
}

/// Predict legacy [`ProfileHint`] with confidence gating (`>= 0.70`).
pub fn predict_profile_hint(
    rgb_bytes: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> Option<ProfileHint> {
    let res = infer_profile_full(rgb_bytes, alpha, width, height);
    match res.best_class? {
        ProfileClass::TypographyMicro => Some(ProfileHint::SmallTypography),
        ProfileClass::FlatVector => {
            if res.estimated_qf < 0.78 {
                Some(ProfileHint::NoisyJpegLogo)
            } else {
                Some(ProfileHint::CrispLogoText)
            }
        }
        ProfileClass::GradientArtwork | ProfileClass::PhotoVector => None,
    }
}

#[cfg(test)]
#[path = "tiny_mlp_profile_tests.rs"]
mod tests;
