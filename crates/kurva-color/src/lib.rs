//! Perceptual Oklab color quantization, anti-aliasing unmixing, alpha support, and Auto Mode diagnostics.
#![forbid(unsafe_code)]

mod aa_ridge_detect;
mod aa_ridge_unmix;
#[cfg(test)]
mod aa_ridge_unmix_tests;
mod adaptive_bw;
mod alpha;
pub mod analyze;
mod analyze_tuning;
mod denoise;
mod error;
mod gradient;
mod gradient_fit;
mod gradient_fit_geom;
mod gradient_ops;
mod guided;
mod halo;
mod halo_sliver;
mod kmlp_codec;
pub mod kmlp_gemm;
pub mod kmlp_loader;
pub mod mumford_shah;
mod oklab;
pub mod oklab_soa;
mod palette;
mod palette_auto;
#[cfg(test)]
mod phase13_tests;
mod pipeline;
mod profile;
pub mod profile_features;
mod profile_features_diag;
mod profile_features_grad;
mod profile_features_pass;
mod refine;
mod refine_components;
mod region;
mod stroke;
mod stroke_ops;
pub mod tiny_mlp_profile;
mod unmix;
mod unmix_math;
mod unmix_ops;
mod unmix_simplex;
mod watershed;

use pipeline::{build_repaired_rgba, run_pipeline, validate_dims};

pub use adaptive_bw::{binarize_adaptive_bradley_roth, estimate_ink_and_bg_colors};
pub use alpha::TRANSPARENT_INDEX;
pub use analyze::{ArtworkProfile, AutoTuning, ImageDiagnostics};
pub use error::{ColorError, ColorError::InvalidBufferSize};
pub use gradient_fit::{fit_graph_gradients, fit_region_gradient};
pub use halo_sliver::reassign_halo_slivers;
pub use oklab_soa::OklabSoaBuffer;
pub use profile::{detect_integer_upscale, downsample_indexed_raster};
pub use watershed::segment_edge_aware_watershed;

use kurva_types::IndexedRaster;

/// Maximum number of palette entries supported by `IndexedRaster`.
pub const MAX_PALETTE_SIZE: usize = 256;

/// Default ceiling explored when automatic palette discovery is enabled.
pub const DEFAULT_AUTO_MAX_COLORS: usize = 48;

/// Quantization controls for RGBA and Auto-K execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeOptions {
    /// Upper palette bound (`1..=256`). Ignored above 255 when transparency is present.
    pub max_colors: usize,
    /// When `true`, estimates the natural palette size automatically up to `max_colors`.
    pub auto_colors: bool,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        Self {
            max_colors: DEFAULT_AUTO_MAX_COLORS,
            auto_colors: true,
        }
    }
}

/// Full result returned by RGBA/Auto-mode quantization.
pub struct QuantizedResult {
    pub raster: IndexedRaster,
    pub rgba_bytes: Vec<u8>,
    pub diagnostics: ImageDiagnostics,
    pub auto_tuning: AutoTuning,
}

/// Quantizes an interleaved RGB8 buffer into an indexed raster.
pub fn quantize_rgb(
    rgb_bytes: &[u8],
    width: usize,
    height: usize,
    max_colors: usize,
) -> Result<IndexedRaster, ColorError> {
    validate_dims(rgb_bytes.len(), width, height, 3, max_colors)?;
    let alpha = alpha::AlphaMap::all_opaque(width * height);
    let (raster, _, _) = run_pipeline(
        rgb_bytes,
        &alpha,
        width,
        height,
        QuantizeOptions {
            max_colors,
            auto_colors: false,
        },
    )?;
    Ok(raster)
}

/// Quantizes an interleaved RGBA8 buffer with full transparency, AA unmixing, and diagnostics.
pub fn quantize_rgba(
    rgba_bytes: &[u8],
    width: usize,
    height: usize,
    options: QuantizeOptions,
) -> Result<QuantizedResult, ColorError> {
    validate_dims(rgba_bytes.len(), width, height, 4, options.max_colors)?;
    let (alpha, rgb_bytes) = alpha::classify_rgba(rgba_bytes, width, height);
    let (raster, diagnostics, auto_tuning) =
        run_pipeline(&rgb_bytes, &alpha, width, height, options)?;
    Ok(QuantizedResult {
        raster,
        rgba_bytes: build_repaired_rgba(&rgb_bytes, &alpha),
        diagnostics,
        auto_tuning,
    })
}

/// Decodes an encoded image byte stream into RGBA8 and quantizes it with diagnostics.
pub fn load_and_quantize_rgba(
    image_bytes: &[u8],
    options: QuantizeOptions,
) -> Result<QuantizedResult, ColorError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|err| ColorError::ImageDecode(err.to_string()))?;
    let (width, height) = (img.width() as usize, img.height() as usize);
    if !img.color().has_alpha() {
        let rgb_bytes = img.into_rgb8().into_raw();
        validate_dims(rgb_bytes.len(), width, height, 3, options.max_colors)?;
        let alpha = alpha::AlphaMap::all_opaque(width * height);
        let (raster, diagnostics, auto_tuning) =
            run_pipeline(&rgb_bytes, &alpha, width, height, options)?;
        return Ok(QuantizedResult {
            raster,
            rgba_bytes: build_repaired_rgba(&rgb_bytes, &alpha),
            diagnostics,
            auto_tuning,
        });
    }
    let raw = img.into_rgba8().into_raw();
    validate_dims(raw.len(), width, height, 4, options.max_colors)?;
    let (alpha, rgb_bytes) = alpha::classify_rgba(&raw, width, height);
    drop(raw);
    let (raster, diagnostics, auto_tuning) =
        run_pipeline(&rgb_bytes, &alpha, width, height, options)?;
    Ok(QuantizedResult {
        raster,
        rgba_bytes: build_repaired_rgba(&rgb_bytes, &alpha),
        diagnostics,
        auto_tuning,
    })
}

/// Decodes an encoded image byte stream into RGB8 and quantizes it, returning both
/// the indexed raster and the decoded RGB8 pixel buffer.
pub fn load_and_quantize_image_with_rgb(
    image_bytes: &[u8],
    max_colors: usize,
) -> Result<(IndexedRaster, Vec<u8>), ColorError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|err| ColorError::ImageDecode(err.to_string()))?;
    let rgb = img.into_rgb8();
    let (width, height) = rgb.dimensions();
    let raw = rgb.into_raw();
    let raster = quantize_rgb(&raw, width as usize, height as usize, max_colors)?;
    Ok((raster, raw))
}

/// Decodes an encoded image byte stream into RGB8 and quantizes it.
pub fn load_and_quantize_image(
    image_bytes: &[u8],
    max_colors: usize,
) -> Result<IndexedRaster, ColorError> {
    load_and_quantize_image_with_rgb(image_bytes, max_colors).map(|(raster, _)| raster)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_adaptive;
#[cfg(test)]
mod tests_alpha_text;
#[cfg(test)]
mod tests_decoders;
#[cfg(test)]
mod tests_gradient_fit;
#[cfg(test)]
mod tests_guided;
#[cfg(test)]
mod tests_profile;
#[cfg(test)]
mod tests_wave1;
