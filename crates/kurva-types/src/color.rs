//! Core color value types and transparency index reservation.

use serde::{Deserialize, Serialize};

/// Reserved palette index representing fully transparent pixels (`alpha == 0`).
///
/// Opaque palette entries occupy indices `0..=254` (maximum 255 entries).
pub const TRANSPARENT_INDEX: u8 = u8::MAX;

/// Maximum number of opaque entries permitted in an [`crate::IndexedRaster`] palette.
pub const MAX_OPAQUE_PALETTE: usize = u8::MAX as usize;

/// 8-bit sRGB color triplet.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct ColorRgb {
    /// Red channel in `[0, 255]`.
    pub r: u8,
    /// Green channel in `[0, 255]`.
    pub g: u8,
    /// Blue channel in `[0, 255]`.
    pub b: u8,
}

impl ColorRgb {
    /// Construct a new 8-bit sRGB color.
    #[inline]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// 8-bit sRGB color with straight alpha channel.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct ColorRgba {
    /// Red channel in `[0, 255]`.
    pub r: u8,
    /// Green channel in `[0, 255]`.
    pub g: u8,
    /// Blue channel in `[0, 255]`.
    pub b: u8,
    /// Alpha coverage channel in `[0, 255]`.
    pub a: u8,
}

impl ColorRgba {
    /// Construct a new 8-bit straight-alpha RGBA color.
    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Return the RGB channels without alpha.
    #[inline]
    pub const fn to_rgb(self) -> ColorRgb {
        ColorRgb::new(self.r, self.g, self.b)
    }
}

/// Perceptual Oklab color coordinates (`f32`) used in dense raster processing.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Oklab {
    /// Perceived lightness in approximately `[0.0, 1.0]`.
    pub l: f32,
    /// Green-red chromaticity axis.
    pub a: f32,
    /// Blue-yellow chromaticity axis.
    pub b: f32,
}

impl Oklab {
    /// Construct a new Oklab color.
    #[inline]
    pub const fn new(l: f32, a: f32, b: f32) -> Self {
        Self { l, a, b }
    }

    /// Return squared Euclidean perceptual distance (`Delta E^2`).
    #[inline]
    pub fn dist_sq(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }

    /// Return Euclidean perceptual distance (`Delta E`).
    #[inline]
    pub fn dist(self, other: Self) -> f32 {
        self.dist_sq(other).sqrt()
    }

    /// Return `true` if all components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.l.is_finite() && self.a.is_finite() && self.b.is_finite()
    }
}
