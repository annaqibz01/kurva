//! Perceptual Oklab color quantization, anti-aliasing unmixing, alpha support, and Auto Mode diagnostics.
#![forbid(unsafe_code)]

mod alpha;
pub mod analyze;
mod denoise;
mod error;
mod gradient;
mod gradient_ops;
mod halo;
mod halo_sliver;
mod oklab;
mod palette;
mod palette_auto;
mod refine;
mod refine_components;
mod region;
mod stroke;
mod stroke_ops;
mod unmix;
mod unmix_math;
mod unmix_ops;

pub use alpha::TRANSPARENT_INDEX;
pub use analyze::{ArtworkProfile, AutoTuning, ImageDiagnostics};
pub use error::{ColorError, ColorError::InvalidBufferSize};
pub use halo_sliver::reassign_halo_slivers;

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

fn validate_dims(
    bytes_len: usize,
    width: usize,
    height: usize,
    channels: usize,
    max_colors: usize,
) -> Result<(), ColorError> {
    if max_colors == 0 || max_colors > MAX_PALETTE_SIZE {
        return Err(ColorError::InvalidPaletteSize(max_colors));
    }
    if width == 0 || height == 0 {
        return Err(ColorError::InvalidBufferSize);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(ColorError::InvalidBufferSize)?;
    if bytes_len != expected {
        return Err(ColorError::InvalidBufferSize);
    }
    Ok(())
}

fn run_pipeline(
    rgb_bytes: &[u8],
    alpha: &alpha::AlphaMap,
    width: usize,
    height: usize,
    options: QuantizeOptions,
) -> Result<(IndexedRaster, ImageDiagnostics, AutoTuning), ColorError> {
    let raw_lab = oklab::raster(rgb_bytes);
    let (lab, jpeg_noise_score) = denoise::maybe_denoise(&raw_lab, alpha, width, height);
    let mut grad_map = gradient::classify(&lab, alpha, width, height);
    let region_map = region::extract(&lab, rgb_bytes, &grad_map, alpha, width, height);
    let mut palette_model = palette::build_with_options(
        &region_map.regions,
        &lab,
        Some(alpha),
        options.max_colors,
        options.auto_colors,
    );
    drop(region_map);
    let mut indices = unmix::assign_indices(
        &lab,
        rgb_bytes,
        &grad_map,
        alpha,
        &palette_model,
        width,
        height,
    );
    grad_map.normals = Vec::new();
    grad_map.magnitudes = Vec::new();
    if options.auto_colors {
        halo::prune_collinear_halos(
            &mut palette_model,
            &lab,
            rgb_bytes,
            &mut indices,
            width,
            height,
        );
        halo_sliver::prune_fragmented_near_duplicates(
            &mut palette_model,
            &lab,
            rgb_bytes,
            &mut indices,
            width,
            height,
            jpeg_noise_score,
        );
    }
    refine::icm_cleanup(
        &lab,
        &palette_model.lab,
        &grad_map,
        &mut indices,
        width,
        height,
        jpeg_noise_score,
    );

    let (diagnostics, auto_tuning) = analyze::analyze_and_tune(
        alpha,
        &grad_map,
        jpeg_noise_score,
        palette_model.rgb.len(),
        width,
        height,
    );
    let raster = IndexedRaster::new(width, height, palette_model.rgb, indices)
        .ok_or(ColorError::InvalidBufferSize)?;
    Ok((raster, diagnostics, auto_tuning))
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

fn build_repaired_rgba(rgb_bytes: &[u8], alpha: &alpha::AlphaMap) -> Vec<u8> {
    let mut out = Vec::with_capacity(alpha.alphas.len() * 4);
    for (rgb, &a) in rgb_bytes.as_chunks::<3>().0.iter().zip(alpha.alphas.iter()) {
        out.push(rgb[0]);
        out.push(rgb[1]);
        out.push(rgb[2]);
        out.push(a);
    }
    out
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
