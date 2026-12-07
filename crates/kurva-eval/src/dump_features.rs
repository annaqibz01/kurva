//! Feature parity JSON exporter (`kurva-eval dump-features`) for `corner_48` and `profile_64`.

use std::fs;
use std::path::Path;

use kurva_color::profile_features::{
    extract_profile_64, PROFILE_FEATURE_NAMES, PROFILE_SCHEMA_HASH,
};
use kurva_color::{OklabSoaBuffer, QuantizeOptions, DEFAULT_AUTO_MAX_COLORS};
use kurva_poly::corner_features::{
    build_window_from_chain, extract_corner_48, CORNER_FEATURE_NAMES, CORNER_SCHEMA_HASH,
};
use serde::Serialize;

use crate::corpus::generate_corpus;
use crate::EvalError;

#[derive(Debug, Serialize)]
pub struct FeatureParityDump {
    pub width: usize,
    pub height: usize,
    pub corner_schema_hash: String,
    pub profile_schema_hash: String,
    pub corner_feature_names: Vec<&'static str>,
    pub profile_feature_names: Vec<&'static str>,
    pub profile_64: Vec<f32>,
    pub corner_48: Vec<Vec<f32>>,
}

/// Extract exact `profile_64` and `corner_48` vectors from an RGBA buffer.
pub fn extract_features_from_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<FeatureParityDump, EvalError> {
    let px = width
        .checked_mul(height)
        .ok_or(EvalError::InvalidImageBuffer {
            width,
            height,
            actual: rgba.len(),
        })?;
    if rgba.len() != px * 4 {
        return Err(EvalError::InvalidImageBuffer {
            width,
            height,
            actual: rgba.len(),
        });
    }
    let mut rgb = Vec::with_capacity(px * 3);
    let mut alpha = Vec::with_capacity(px);
    let mut has_alpha = false;
    for chunk in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&chunk[0..3]);
        alpha.push(chunk[3]);
        if chunk[3] < 255 {
            has_alpha = true;
        }
    }

    let profile_vec =
        extract_profile_64(&rgb, has_alpha.then_some(alpha.as_slice()), width, height);
    let qres = kurva_color::quantize_rgba(
        rgba,
        width,
        height,
        QuantizeOptions {
            max_colors: DEFAULT_AUTO_MAX_COLORS,
            auto_colors: true,
        },
    )
    .map_err(|e| EvalError::PipelineFailure {
        stage: "kurva-color",
        message: e.to_string(),
    })?;
    let graph = kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
        .map_err(|e| EvalError::PipelineFailure {
            stage: "kurva-contour",
            message: e.to_string(),
        })?;
    let oklab = OklabSoaBuffer::from_rgb_bytes(&rgb, width, height);

    let mut corner_48 = Vec::new();
    for chain in &graph.chains {
        let is_closed = chain.start_node == chain.end_node;
        if chain.samples.len() < 3 {
            continue;
        }
        let range = if is_closed {
            0..chain.samples.len()
        } else {
            1..chain.samples.len() - 1
        };
        for idx in range {
            let win = build_window_from_chain(&chain.samples, idx, is_closed);
            corner_48.push(extract_corner_48(&win, oklab.as_ref()).to_vec());
        }
    }

    Ok(FeatureParityDump {
        width,
        height,
        corner_schema_hash: format!("0x{CORNER_SCHEMA_HASH:016x}"),
        profile_schema_hash: format!("0x{PROFILE_SCHEMA_HASH:016x}"),
        corner_feature_names: CORNER_FEATURE_NAMES.to_vec(),
        profile_feature_names: PROFILE_FEATURE_NAMES.to_vec(),
        profile_64: profile_vec.to_vec(),
        corner_48,
    })
}

/// Extract features from an image file (or first synthetic corpus image if `input` is `None`).
pub fn dump_features_json(
    input: Option<&Path>,
    output: Option<&Path>,
) -> Result<String, EvalError> {
    let (rgba, width, height) = if let Some(path) = input {
        let img = image::open(path)
            .map_err(|e| EvalError::PipelineFailure {
                stage: "decode",
                message: e.to_string(),
            })?
            .to_rgba8();
        let (w, h) = img.dimensions();
        (img.into_raw(), w as usize, h as usize)
    } else {
        let cases = generate_corpus(true);
        let first = cases.first().ok_or(EvalError::PipelineFailure {
            stage: "corpus",
            message: "empty corpus".to_string(),
        })?;
        (
            first.image.data.clone(),
            first.image.width,
            first.image.height,
        )
    };
    let dump = extract_features_from_rgba(&rgba, width, height)?;
    let json = serde_json::to_string_pretty(&dump)?;
    if let Some(out_path) = output {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(out_path, format!("{json}\n"))?;
    }
    Ok(json)
}
