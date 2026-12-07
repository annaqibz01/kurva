//! Hardware-adaptive `KMLP` v1 (`48 -> 320 -> 320 -> 320 (residual) -> 96 -> 4`) corner classifier
//! with batched `[N, 48]` inference, collinearity pre-filter, and reversal equivariance.

use std::sync::LazyLock;

use kurva_color::kmlp_gemm::{forward_batch, temperature_softmax};
use kurva_color::kmlp_loader::{load_env_or_embedded, KmlpError, KmlpModel, KmlpModelKind};
use kurva_color::OklabSoaBuffer;
use kurva_types::{CornerClass, Point2D};

use crate::corner_features::CORNER_SCHEMA_HASH;

pub use crate::corner_features::{
    build_window_from_chain, extract_corner_48, CORNER_FEATURE_NAMES,
    CORNER_SCHEMA_HASH as SCHEMA_HASH,
};

const CONFIDENCE_THRESHOLD: f32 = 0.70;
const COLLINEAR_COS_THRESHOLD: f64 = 0.999_657_32; // cos(1.5 deg)
const EMBEDDED_CORNER_BIN: &[u8] = include_bytes!("../assets/corner_mlp.bin");

static DEFAULT_CORNER_MODEL: LazyLock<Result<KmlpModel, KmlpError>> = LazyLock::new(|| {
    KmlpModel::from_bytes(
        EMBEDDED_CORNER_BIN,
        KmlpModelKind::Corner,
        CORNER_SCHEMA_HASH,
    )
});

/// Load the active Corner `KMLP` model (honoring `KURVA_CORNER_MLP_PATH` override if set).
pub fn load_corner_model() -> Result<KmlpModel, KmlpError> {
    if std::env::var_os("KURVA_CORNER_MLP_PATH").is_some_and(|v| !v.is_empty()) {
        return load_env_or_embedded(
            "KURVA_CORNER_MLP_PATH",
            EMBEDDED_CORNER_BIN,
            KmlpModelKind::Corner,
            CORNER_SCHEMA_HASH,
        );
    }
    match &*DEFAULT_CORNER_MODEL {
        Ok(m) => Ok(m.clone()),
        Err(_) => KmlpModel::from_bytes(
            EMBEDDED_CORNER_BIN,
            KmlpModelKind::Corner,
            CORNER_SCHEMA_HASH,
        ),
    }
}

/// Fast collinearity pre-filter returning `true` when `prev -> curr -> next` turns `< 1.5 deg`.
#[inline]
pub fn is_collinear_vertex(prev: Point2D<f64>, curr: Point2D<f64>, next: Point2D<f64>) -> bool {
    let (ux, uy) = (curr.x - prev.x, curr.y - prev.y);
    let (vx, vy) = (next.x - curr.x, next.y - curr.y);
    let lu = ux.hypot(uy);
    let lv = vx.hypot(vy);
    if lu <= 1.0e-9 || lv <= 1.0e-9 || !lu.is_finite() || !lv.is_finite() {
        return true;
    }
    let cos_theta = (ux * vx + uy * vy) / (lu * lv);
    cos_theta >= COLLINEAR_COS_THRESHOLD
}

/// Batched `[N, 48]` forward pass returning `[N, 4]` logits using a specific `KmlpModel`.
pub fn infer_corner_logits_batch_with_model(
    model: &KmlpModel,
    features: &[[f32; 48]],
) -> Vec<[f32; 4]> {
    if features.is_empty() {
        return Vec::new();
    }
    let mut flat = Vec::with_capacity(features.len() * 48);
    for f in features {
        flat.extend_from_slice(f);
    }
    let out = forward_batch(model, &flat, features.len());
    out.as_chunks::<4>().0.to_vec()
}

/// Batched `[N, 48]` forward pass returning `[N, 4]` logits using the active Corner `KMLP` v1 model.
pub fn infer_corner_logits_batch(features: &[[f32; 48]]) -> Vec<[f32; 4]> {
    let Ok(model) = load_corner_model() else {
        return vec![[0.0; 4]; features.len()];
    };
    infer_corner_logits_batch_with_model(&model, features)
}

/// Batched 4-way corner classification (`SingleCurve`, `LineLine`, `CurveLine`, `InflectionAnchor`)
/// across all candidate 17-vertex windows with collinearity pre-filtering and reversal equivariance.
pub fn predict_corner_classes_batch(
    windows: &[[Point2D<f64>; 17]],
    oklab: Option<&OklabSoaBuffer>,
) -> Vec<Option<CornerClass>> {
    let mut results = vec![None; windows.len()];
    if windows.is_empty() {
        return results;
    }

    let mut active_indices = Vec::new();
    let mut feat_batch = Vec::new();
    for (idx, win) in windows.iter().enumerate() {
        if is_collinear_vertex(win[7], win[8], win[9]) {
            results[idx] = Some(CornerClass::SingleCurve);
            continue;
        }
        let mut rev = *win;
        rev.reverse();
        feat_batch.push(extract_corner_48(win, oklab));
        feat_batch.push(extract_corner_48(&rev, oklab));
        active_indices.push(idx);
    }
    if active_indices.is_empty() {
        return results;
    }

    let Ok(model) = load_corner_model() else {
        return results;
    };
    let logits = infer_corner_logits_batch_with_model(&model, &feat_batch);
    let mut probs = [0.0f32; 4];
    for (pos, &orig_idx) in active_indices.iter().enumerate() {
        let l_fwd = logits[pos * 2];
        let l_rev = logits[pos * 2 + 1];
        let avg = [
            0.5 * (l_fwd[0] + l_rev[0]),
            0.5 * (l_fwd[1] + l_rev[1]),
            0.5 * (l_fwd[2] + l_rev[2]),
            0.5 * (l_fwd[3] + l_rev[3]),
        ];
        if !temperature_softmax(&avg, model.temperature, &mut probs) {
            continue;
        }
        let best = probs
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((cls_idx, best_p)) = best {
            if best_p.is_finite() && best_p >= CONFIDENCE_THRESHOLD {
                results[orig_idx] = Some(match cls_idx {
                    0 => CornerClass::SingleCurve,
                    1 => CornerClass::LineLine,
                    2 => CornerClass::CurveLine,
                    _ => CornerClass::InflectionAnchor,
                });
            }
        }
    }
    results
}

/// Convenience single-vertex 5-point wrapper around [`predict_corner_classes_batch`].
pub fn predict_corner_class(
    prev2: Point2D<f64>,
    prev1: Point2D<f64>,
    curr: Point2D<f64>,
    next1: Point2D<f64>,
    next2: Point2D<f64>,
    _local_clearance: f64,
) -> Option<CornerClass> {
    let win = [
        prev2, prev2, prev2, prev2, prev2, prev2, prev2, prev1, curr, next1, next2, next2, next2,
        next2, next2, next2, next2,
    ];
    predict_corner_classes_batch(&[win], None)
        .into_iter()
        .next()
        .flatten()
}

#[cfg(test)]
#[path = "tiny_mlp_corner_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tiny_mlp_corner_eval_tests.rs"]
mod eval_tests;
