//! Typed error definitions for `kurva-types`.

use thiserror::Error;

/// Errors returned when constructing or validating core raster IR structures.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TypesError {
    /// Image dimensions overflowed checked integer arithmetic.
    #[error("image dimensions {width}x{height} overflow pixel count")]
    DimensionOverflow {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },

    /// Buffer length did not match the expected `width * height`.
    #[error("buffer '{field}' length {actual} does not match expected {expected}")]
    InvalidBufferLength {
        /// Name of the validated field.
        field: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },

    /// Palette exceeded the opaque capacity reserved before `TRANSPARENT_INDEX`.
    #[error("palette length {len} exceeds maximum opaque capacity {max}")]
    PaletteFull {
        /// Observed palette length.
        len: usize,
        /// Maximum supported opaque palette size (255).
        max: usize,
    },

    /// An index referenced a palette slot that does not exist and is not `TRANSPARENT_INDEX`.
    #[error("pixel index {index} is out of bounds for palette length {palette_len}")]
    IndexOutOfBounds {
        /// Offending pixel index.
        index: u8,
        /// Current palette length.
        palette_len: usize,
    },
}
