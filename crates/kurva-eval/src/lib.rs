//! Pure-Rust analytical evaluation harness and visual regression gates for `kurva`.
#![forbid(unsafe_code)]

pub mod corpus;
pub mod corpus_jpeg;
pub mod corpus_shapes;
pub mod dump_features;
mod gradient_raster;
pub mod green_area;
pub mod metrics;
pub mod metrics_geom;
pub mod pareto_gate;
pub mod pareto_metrics;
pub mod pareto_precision;
pub mod pareto_report;
pub mod pareto_topo;
pub mod rasterizer;
pub mod report;
mod stroke_raster;

#[cfg(test)]
mod diff_ab_tests;
#[cfg(test)]
mod pareto_tests;
#[cfg(test)]
mod tests;

use thiserror::Error;

/// Errors returned by `kurva-eval` rasterization, pipeline execution, or regression gates.
#[derive(Debug, Error)]
pub enum EvalError {
    #[error("invalid image dimensions {width}x{height} for buffer of {actual} bytes")]
    InvalidImageBuffer {
        width: usize,
        height: usize,
        actual: usize,
    },
    #[error("non-finite coordinate encountered in geometry")]
    NonFiniteCoordinate,
    #[error("pipeline stage `{stage}` failed: {message}")]
    PipelineFailure {
        stage: &'static str,
        message: String,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Row-major RGBA8 image buffer used as ground-truth and rendered output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaImage {
    /// Creates a solid-filled RGBA8 image buffer.
    pub fn filled(width: usize, height: usize, rgba: [u8; 4]) -> Result<Self, EvalError> {
        let len = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(4))
            .ok_or(EvalError::InvalidImageBuffer {
                width,
                height,
                actual: 0,
            })?;
        let mut data = Vec::with_capacity(len);
        for _ in 0..(width * height) {
            data.extend_from_slice(&rgba);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Wraps an existing RGBA8 buffer after validating its exact byte length.
    pub fn from_raw(width: usize, height: usize, data: Vec<u8>) -> Result<Self, EvalError> {
        let expected = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(4))
            .ok_or(EvalError::InvalidImageBuffer {
                width,
                height,
                actual: data.len(),
            })?;
        if data.len() != expected {
            return Err(EvalError::InvalidImageBuffer {
                width,
                height,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Reads an `[r, g, b, a]` pixel, returning `[0, 0, 0, 0]` if out of bounds.
    pub fn get_pixel(&self, x: usize, y: usize) -> [u8; 4] {
        if x >= self.width || y >= self.height {
            return [0, 0, 0, 0];
        }
        let idx = (y * self.width + x) * 4;
        [
            self.data[idx],
            self.data[idx + 1],
            self.data[idx + 2],
            self.data[idx + 3],
        ]
    }

    /// Writes an `[r, g, b, a]` pixel if `(x, y)` is within bounds.
    pub fn set_pixel(&mut self, x: usize, y: usize, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) * 4;
        self.data[idx] = rgba[0];
        self.data[idx + 1] = rgba[1];
        self.data[idx + 2] = rgba[2];
        self.data[idx + 3] = rgba[3];
    }
}
