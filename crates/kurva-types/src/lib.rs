#![forbid(unsafe_code)]
//! Fundamental color and intermediate representation (IR) types for the `kurva` workspace.

pub mod color;
pub mod error;
pub mod raster;

pub use color::{ColorRgb, ColorRgba, Oklab, MAX_OPAQUE_PALETTE, TRANSPARENT_INDEX};
pub use error::TypesError;
pub use raster::{
    ColorMode, DetailLevel, GradientCandidate, ImageDiagnostics, IndexedRaster, UnmixSample,
};
