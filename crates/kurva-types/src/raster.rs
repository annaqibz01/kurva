//! Hybrid indexed raster intermediate representation and diagnostics metadata.

use serde::{Deserialize, Serialize};

use crate::color::{ColorRgb, MAX_OPAQUE_PALETTE, TRANSPARENT_INDEX};
use crate::error::TypesError;

/// High-level image category preset controlling quantization and cleanup heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorMode {
    /// Automatically classify the input image as `Logo`, `LogoAa`, or `Photo`.
    #[default]
    Auto,
    /// Flat solid-fill artwork, icons, logos, and sharp typography.
    Logo,
    /// Anti-aliased artwork, smooth UI illustrations, and soft-edged logos.
    LogoAa,
    /// Photographic or complex textured images with continuous tonal variation.
    Photo,
}

/// Detail level preset controlling palette capacity, merge tolerance, and smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DetailLevel {
    /// Aggressive simplification with compact palette and stronger cleanup.
    Low,
    /// Balanced default between fidelity and region cleanliness.
    #[default]
    Med,
    /// High fidelity preserving subtle tonal differences and fine edges.
    High,
}

/// Sub-pixel color unmixing weights computed in premultiplied linear sRGB on boundary pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnmixSample {
    /// Pixel column coordinate.
    pub x: u32,
    /// Pixel row coordinate.
    pub y: u32,
    /// Dominant palette index contributing to the pixel.
    pub primary: u8,
    /// Secondary palette index contributing to the pixel.
    pub secondary: u8,
    /// Optional third palette index near triple junctions.
    #[serde(default)]
    pub tertiary: Option<u8>,
    /// Linear-light blend weight for `primary` in `[0.0, 1.0]`.
    pub w_primary: f32,
    /// Linear-light blend weight for `secondary` in `[0.0, 1.0]`.
    pub w_secondary: f32,
    /// Linear-light blend weight for `tertiary` in `[0.0, 1.0]`.
    #[serde(default)]
    pub w_tertiary: f32,
    /// Residual linear-light Euclidean error after projection.
    pub residual: f32,
}

/// Metadata identifying a connected region whose interior color follows a smooth linear ramp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientCandidate {
    /// Deterministic connected-component identifier within the indexed raster.
    pub region_id: u32,
    /// Discrete palette index representing the region in `IndexedRaster::indices`.
    pub palette_index: u8,
    /// Inclusive-exclusive bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox: [u32; 4],
    /// Unit direction vector X component of the fitted linear ramp.
    pub dir_x: f32,
    /// Unit direction vector Y component of the fitted linear ramp.
    pub dir_y: f32,
    /// Predicted sRGB color at the start of the gradient projection.
    pub start_rgb: ColorRgb,
    /// Predicted sRGB color at the end of the gradient projection.
    pub end_rgb: ColorRgb,
    /// Coefficient of determination (`R^2`) of the Oklab linear regression in `[0.0, 1.0]`.
    pub r_squared: f32,
}

/// Image characteristics measured prior to quantization and cleanup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageDiagnostics {
    /// Input width in pixels.
    pub width: u32,
    /// Input height in pixels.
    pub height: u32,
    /// Ratio of luminance gradient energy across 8x8 JPEG block seams vs interior edges.
    pub jpeg_block_score: f32,
    /// High-frequency ringing overshoot energy near strong luminance edges.
    pub ringing_score: f32,
    /// Fraction of edge pixels collinear with adjacent plateaus in linear sRGB.
    pub aa_edge_ratio: f32,
    /// Approximate ratio of unique quantized colors relative to total opaque pixels.
    pub unique_color_ratio: f32,
    /// Whether any fully transparent (`alpha == 0`) pixel was observed.
    pub has_transparency: bool,
    /// Fraction of pixels with partial alpha coverage (`1..=254`).
    pub semi_transparent_ratio: f32,
    /// Category predicted by the automatic classifier.
    pub detected_mode: ColorMode,
    /// Effective category applied after resolving overrides.
    pub resolved_mode: ColorMode,
    /// Effective detail level applied after resolving overrides.
    pub resolved_level: DetailLevel,
    /// Whether conditional denoising was executed on this image.
    pub denoise_applied: bool,
}

/// Hybrid indexed raster intermediate representation emitted by `kurva-color`.
///
/// Retains backward compatibility with legacy fixtures containing only
/// `width`, `height`, `palette`, and `indices` via `#[serde(default)]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexedRaster {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Canonical opaque palette entries (indices `0..=254`).
    pub palette: Vec<ColorRgb>,
    /// Row-major palette index per pixel; `TRANSPARENT_INDEX` (`255`) means transparent.
    pub indices: Vec<u8>,
    /// Optional row-major continuous alpha coverage (`0..=255`) preserving soft edges/shadows.
    #[serde(default)]
    pub alpha_map: Vec<u8>,
    /// Optional row-major mask marking pure translucent pixels (e.g., soft drop shadows)
    /// separated from opaque vector labels so `kurva-contour` does not emit hard shadow paths.
    #[serde(default)]
    pub translucent_mask: Vec<bool>,
    /// Optional original straight sRGB colors for pixels where `translucent_mask[i] == true`
    /// (stored when non-empty for lossless soft-shadow reconstruction).
    #[serde(default)]
    pub translucent_rgb: Vec<ColorRgb>,
    /// Sub-pixel linear sRGB unmixing samples along label boundaries.
    #[serde(default)]
    pub unmix_samples: Vec<UnmixSample>,
    /// Detected smooth gradient regions for downstream SVG/curve stages.
    #[serde(default)]
    pub gradient_candidates: Vec<GradientCandidate>,
    /// Input diagnostics and resolved preset metadata.
    #[serde(default)]
    pub diagnostics: Option<ImageDiagnostics>,
}

impl IndexedRaster {
    /// Validate dimensions, palette capacity, buffer sizes, and index bounds using checked math.
    pub fn validate(&self) -> Result<(), TypesError> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or(TypesError::DimensionOverflow {
                width: self.width,
                height: self.height,
            })?;

        if self.palette.len() > MAX_OPAQUE_PALETTE {
            return Err(TypesError::PaletteFull {
                len: self.palette.len(),
                max: MAX_OPAQUE_PALETTE,
            });
        }

        if self.indices.len() != expected {
            return Err(TypesError::InvalidBufferLength {
                field: "indices",
                expected,
                actual: self.indices.len(),
            });
        }

        if !self.alpha_map.is_empty() && self.alpha_map.len() != expected {
            return Err(TypesError::InvalidBufferLength {
                field: "alpha_map",
                expected,
                actual: self.alpha_map.len(),
            });
        }

        if !self.translucent_mask.is_empty() && self.translucent_mask.len() != expected {
            return Err(TypesError::InvalidBufferLength {
                field: "translucent_mask",
                expected,
                actual: self.translucent_mask.len(),
            });
        }

        if !self.translucent_rgb.is_empty() && self.translucent_rgb.len() != expected {
            return Err(TypesError::InvalidBufferLength {
                field: "translucent_rgb",
                expected,
                actual: self.translucent_rgb.len(),
            });
        }

        let palette_len = self.palette.len();
        for &idx in &self.indices {
            if idx != TRANSPARENT_INDEX && (idx as usize) >= palette_len {
                return Err(TypesError::IndexOutOfBounds {
                    index: idx,
                    palette_len,
                });
            }
        }

        Ok(())
    }
}
