//! Extensible, pointer-free planar VectorGraph intermediate representation.

use crate::{BezierSegment, ColorRgb, Point2D, VectorPath};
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
}

fn pt_finite(p: Point2D<f64>) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

/// Reverse a cubic Bezier segment's control points bit-identically.
pub fn reverse_bezier(seg: BezierSegment) -> BezierSegment {
    BezierSegment {
        p0: seg.p3,
        p1: seg.p2,
        p2: seg.p1,
        p3: seg.p0,
    }
}

impl VectorGraph {
    /// Validate finite coordinates, valid indices, closed cycles, and side-region pairing.
    pub fn validate_watertightness(&self) -> Result<(), String> {
        for (i, n) in self.nodes.iter().enumerate() {
            if !pt_finite(n.pos) {
                return Err(format!("node {i} has non-finite position"));
            }
        }
        for (i, c) in self.chains.iter().enumerate() {
            if c.start_node >= self.nodes.len() || c.end_node >= self.nodes.len() {
                return Err(format!("chain {i} references out-of-bounds node"));
            }
            if !c.samples.iter().copied().all(pt_finite) {
                return Err(format!("chain {i} has non-finite sample"));
            }
            if !c
                .segments
                .iter()
                .all(|s| pt_finite(s.p0) && pt_finite(s.p1) && pt_finite(s.p2) && pt_finite(s.p3))
            {
                return Err(format!("chain {i} has non-finite bezier control point"));
            }
            for r in [c.left_region, c.right_region].into_iter().flatten() {
                if r >= self.regions.len() {
                    return Err(format!("chain {i} references out-of-bounds region {r}"));
                }
            }
        }
        for (r_idx, r) in self.regions.iter().enumerate() {
            if !r.signed_area.is_finite() {
                return Err(format!("region {r_idx} has non-finite signed_area"));
            }
            if r.parent_region.is_some_and(|p| p >= self.regions.len()) {
                return Err(format!("region {r_idx} has invalid parent_region"));
            }
            self.validate_loop(r_idx, r.id, &r.outer, "outer")?;
            for (h_idx, hole) in r.holes.iter().enumerate() {
                self.validate_loop(r_idx, r.id, hole, &format!("hole[{h_idx}]"))?;
            }
        }
        Ok(())
    }

    fn validate_loop(
        &self,
        r_idx: usize,
        region_id: usize,
        cycle: &[DirectedChainRef],
        label: &str,
    ) -> Result<(), String> {
        if cycle.is_empty() {
            return Err(format!("region {r_idx} {label} loop is empty"));
        }
        for (i, dref) in cycle.iter().enumerate() {
            let chain = self
                .chains
                .get(dref.chain_id)
                .ok_or_else(|| format!("region {r_idx} {label} invalid chain {}", dref.chain_id))?;
            let expected_side = if dref.reversed {
                chain.right_region
            } else {
                chain.left_region
            };
            if expected_side != Some(region_id) {
                return Err(format!(
                    "region {r_idx} {label} chain {} side mismatch",
                    dref.chain_id
                ));
            }
            let next_ref = cycle[(i + 1) % cycle.len()];
            let next_chain = self.chains.get(next_ref.chain_id).ok_or_else(|| {
                format!("region {r_idx} {label} invalid chain {}", next_ref.chain_id)
            })?;
            let end_node = if dref.reversed {
                chain.start_node
            } else {
                chain.end_node
            };
            let next_start = if next_ref.reversed {
                next_chain.end_node
            } else {
                next_chain.start_node
            };
            if end_node != next_start {
                return Err(format!(
                    "region {r_idx} {label} discontinuity at {i}: {end_node} != {next_start}"
                ));
            }
        }
        Ok(())
    }

    /// Project regions in canonical signed-area order into closed [`VectorPath`]s.
    pub fn to_vector_paths(&self) -> Vec<VectorPath> {
        let mut order: Vec<usize> = (0..self.regions.len()).collect();
        order.sort_by(|&a, &b| {
            self.regions[b]
                .signed_area
                .abs()
                .total_cmp(&self.regions[a].signed_area.abs())
                .then_with(|| self.regions[a].id.cmp(&self.regions[b].id))
        });
        let mut out = Vec::with_capacity(self.regions.len());
        for idx in order {
            let region = &self.regions[idx];
            let color_id = self
                .palette
                .iter()
                .position(|&c| c == region.color)
                .and_then(|p| u8::try_from(p).ok())
                .unwrap_or(0);
            out.push(VectorPath {
                color_id,
                segments: self.collect_loop_segments(&region.outer),
                is_closed: true,
            });
            for hole in &region.holes {
                out.push(VectorPath {
                    color_id,
                    segments: self.collect_loop_segments(hole),
                    is_closed: true,
                });
            }
        }
        out
    }

    fn collect_loop_segments(&self, cycle: &[DirectedChainRef]) -> Vec<BezierSegment> {
        let mut segs = Vec::new();
        for dref in cycle {
            let Some(chain) = self.chains.get(dref.chain_id) else {
                continue;
            };
            if !chain.segments.is_empty() {
                if dref.reversed {
                    segs.extend(chain.segments.iter().rev().copied().map(reverse_bezier));
                } else {
                    segs.extend_from_slice(&chain.segments);
                }
            } else if chain.samples.len() >= 2 {
                let pairs: Vec<(Point2D<f64>, Point2D<f64>)> = if dref.reversed {
                    chain
                        .samples
                        .windows(2)
                        .rev()
                        .map(|w| (w[1], w[0]))
                        .collect()
                } else {
                    chain.samples.windows(2).map(|w| (w[0], w[1])).collect()
                };
                for (a, b) in pairs {
                    let p1 = Point2D::new(a.x + (b.x - a.x) / 3.0, a.y + (b.y - a.y) / 3.0);
                    let p2 =
                        Point2D::new(a.x + 2.0 * (b.x - a.x) / 3.0, a.y + 2.0 * (b.y - a.y) / 3.0);
                    segs.push(BezierSegment {
                        p0: a,
                        p1,
                        p2,
                        p3: b,
                    });
                }
            }
        }
        segs
    }
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
