//! Typed error definitions for `kurva-color`.

use kurva_types::TypesError;
use thiserror::Error;

/// Errors returned by `kurva-color` processing, evaluation, or visualization.
#[derive(Debug, Error)]
pub enum ColorError {
    /// Core raster IR validation or arithmetic failure.
    #[error(transparent)]
    Types(#[from] TypesError),

    /// Image decoding or encoding failure from the `image` crate.
    #[error("image codec error: {0}")]
    Image(#[from] image::ImageError),

    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Input image had zero width or zero height.
    #[error("image dimensions must be non-zero, got {width}x{height}")]
    EmptyImage {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Image dimensions overflowed checked buffer arithmetic or exceeded safety bounds.
    #[error("image dimensions {width}x{height} exceed safe allocation limits")]
    DimensionOverflow {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Caller provided an invalid configuration parameter.
    #[error("invalid color configuration: {0}")]
    InvalidConfig(String),
}
