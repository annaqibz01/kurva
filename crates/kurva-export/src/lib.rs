//! Pure safe-Rust CAD and print exporters (DXF R12/R2000, Vector PDF 1.4, EPS 3.0).
#![forbid(unsafe_code)]

pub mod dxf;
pub mod eps;
mod geom;
pub mod pdf;

use kurva_types::VectorGraph;
use thiserror::Error;

/// Errors returned during CAD/print serialization.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("canvas dimensions must be non-zero, got {width}x{height}")]
    EmptyCanvas { width: usize, height: usize },
    #[error("non-finite coordinate encountered during export")]
    NonFiniteCoordinate,
    #[error("invalid VectorGraph: {0}")]
    InvalidGraph(String),
}

/// Supported CLI/exporter output formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExportFormat {
    #[default]
    Svg,
    Dxf,
    Pdf,
    Eps,
}

/// Supported ASCII DXF specification versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DxfVersion {
    R12,
    #[default]
    R2000,
}

/// Serialize `graph` into deterministic ASCII DXF (`R12` or `R2000`).
pub fn render_dxf(graph: &VectorGraph, version: DxfVersion) -> Result<String, ExportError> {
    dxf::render_dxf(graph, version)
}

/// Serialize `graph` into deterministic single-page PDF 1.4 bytes.
pub fn render_pdf(graph: &VectorGraph) -> Result<Vec<u8>, ExportError> {
    pdf::render_pdf(graph)
}

/// Serialize `graph` into deterministic DSC-compliant EPS 3.0.
pub fn render_eps(graph: &VectorGraph) -> Result<String, ExportError> {
    eps::render_eps(graph)
}
