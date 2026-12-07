//! Extensible, pointer-free planar VectorGraph intermediate representation.

use crate::{BezierSegment, ColorRgb, Point2D};
use serde::{Deserialize, Serialize};

/// Fill styling for a planar region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FillStyle {
    Solid(ColorRgb),
    LinearGradient {
        start: Point2D<f64>,
        end: Point2D<f64>,
        stops: Vec<(f64, ColorRgb)>,
        opacity: f64,
    },
    RadialGradient {
        center: Point2D<f64>,
        radius: f64,
        stops: Vec<(f64, ColorRgb)>,
        opacity: f64,
    },
}

impl Default for FillStyle {
    fn default() -> Self {
        Self::Solid(ColorRgb::new(0, 0, 0))
    }
}

/// Analytic curve primitive fitted to a chain or sub-chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CurvePrimitive {
    Line {
        start: Point2D<f64>,
        end: Point2D<f64>,
    },
    QuadBezier {
        p0: Point2D<f64>,
        p1: Point2D<f64>,
        p2: Point2D<f64>,
    },
    CubicBezier(BezierSegment),
    CircularArc {
        center: Point2D<f64>,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
    },
    EllipticalArc {
        center: Point2D<f64>,
        rx: f64,
        ry: f64,
        rotation: f64,
        start_angle: f64,
        sweep_angle: f64,
    },
}

/// Semantic shape classification for a closed region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RecognizedShape {
    Circle,
    Ellipse,
    RoundedRect,
    Polygon,
    Star,
}

/// Topological 0-cell (junction or canvas corner) in the planar graph.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphNode {
    pub id: usize,
    pub pos: Point2D<f64>,
    pub valence: usize,
    pub is_canvas_edge: bool,
    pub pinned: bool,
}

impl Default for GraphNode {
    fn default() -> Self {
        Self {
            id: 0,
            pos: Point2D::new(0.0, 0.0),
            valence: 0,
            is_canvas_edge: false,
            pinned: false,
        }
    }
}

/// Canonical undirected boundary 1-cell shared between up to two regions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct GraphChain {
    pub id: usize,
    pub start_node: usize,
    pub end_node: usize,
    pub samples: Vec<Point2D<f64>>,
    pub segments: Vec<BezierSegment>,
    pub primitives: Vec<CurvePrimitive>,
    pub left_region: Option<usize>,
    pub right_region: Option<usize>,
    pub is_corner_start: bool,
    pub is_corner_end: bool,
    #[serde(default)]
    pub stroke_width: Option<f64>,
    #[serde(default)]
    pub inflection_indices: Vec<usize>,
}

/// Directed reference to a canonical [`GraphChain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DirectedChainRef {
    pub chain_id: usize,
    pub reversed: bool,
}

/// Closed 2-cell region bounded by an outer chain cycle and optional hole cycles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphRegion {
    pub id: usize,
    pub color: ColorRgb,
    pub fill: FillStyle,
    pub outer: Vec<DirectedChainRef>,
    pub holes: Vec<Vec<DirectedChainRef>>,
    pub signed_area: f64,
    pub parent_region: Option<usize>,
    pub shape: Option<RecognizedShape>,
}

impl Default for GraphRegion {
    fn default() -> Self {
        Self {
            id: 0,
            color: ColorRgb::new(0, 0, 0),
            fill: FillStyle::default(),
            outer: Vec::new(),
            holes: Vec::new(),
            signed_area: 0.0,
            parent_region: None,
            shape: None,
        }
    }
}

/// Persistent, pointer-free planar vector graph shared across pipeline stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VectorGraph {
    pub width: usize,
    pub height: usize,
    pub palette: Vec<ColorRgb>,
    pub nodes: Vec<GraphNode>,
    pub chains: Vec<GraphChain>,
    pub regions: Vec<GraphRegion>,
    #[serde(default)]
    pub upscale_factor: usize,
    #[serde(default)]
    pub bg_color: Option<ColorRgb>,
    #[serde(default)]
    pub is_pixel_art: bool,
    #[serde(default)]
    pub adaptive_mvc_lambda: Option<f64>,
    #[serde(default)]
    pub estimated_qf: Option<f64>,
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
