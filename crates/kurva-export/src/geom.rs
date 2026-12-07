//! Shared validation, Y-up transform, deterministic region ordering, and Bezier flattening.

use kurva_types::{
    reverse_bezier, BezierSegment, DirectedChainRef, GraphChain, Point2D, VectorGraph,
};

use crate::ExportError;

const MAX_FLATTEN_DEPTH: usize = 8;

/// Validate canvas dimensions, graph watertightness, and coordinate finiteness.
pub fn validate_graph(graph: &VectorGraph) -> Result<(), ExportError> {
    if graph.width == 0 || graph.height == 0 {
        return Err(ExportError::EmptyCanvas {
            width: graph.width,
            height: graph.height,
        });
    }
    graph
        .validate_watertightness()
        .map_err(ExportError::InvalidGraph)?;
    for node in &graph.nodes {
        if !node.pos.x.is_finite() || !node.pos.y.is_finite() {
            return Err(ExportError::NonFiniteCoordinate);
        }
    }
    for chain in &graph.chains {
        for pt in &chain.samples {
            if !pt.x.is_finite() || !pt.y.is_finite() {
                return Err(ExportError::NonFiniteCoordinate);
            }
        }
        for seg in &chain.segments {
            for pt in [seg.p0, seg.p1, seg.p2, seg.p3] {
                if !pt.x.is_finite() || !pt.y.is_finite() {
                    return Err(ExportError::NonFiniteCoordinate);
                }
            }
        }
    }
    Ok(())
}

/// Transform top-down raster Y into CAD/PostScript/PDF bottom-up Y.
#[inline]
pub fn y_up(y: f64, height: usize) -> f64 {
    height as f64 - y
}

/// Return region indices sorted deterministically by descending area then ascending id.
pub fn ordered_region_indices(graph: &VectorGraph) -> Vec<usize> {
    let mut order: Vec<usize> = (0..graph.regions.len()).collect();
    order.sort_by(|&a, &b| {
        graph.regions[b]
            .signed_area
            .abs()
            .total_cmp(&graph.regions[a].signed_area.abs())
            .then_with(|| graph.regions[a].id.cmp(&graph.regions[b].id))
    });
    order
}

/// Convert a directed chain cycle into contiguous [`BezierSegment`]s.
pub fn chain_refs_to_segments(
    graph: &VectorGraph,
    refs: &[DirectedChainRef],
) -> Vec<BezierSegment> {
    let mut segs = Vec::new();
    for cref in refs {
        let Some(chain) = graph.chains.iter().find(|c| c.id == cref.chain_id) else {
            continue;
        };
        append_chain_segments(chain, cref.reversed, &mut segs);
    }
    segs
}

fn append_chain_segments(chain: &GraphChain, reversed: bool, out: &mut Vec<BezierSegment>) {
    if !chain.segments.is_empty() {
        if reversed {
            for seg in chain.segments.iter().rev() {
                out.push(reverse_bezier(*seg));
            }
        } else {
            out.extend_from_slice(&chain.segments);
        }
        return;
    }
    if chain.samples.len() >= 2 {
        let pts: Vec<Point2D<f64>> = if reversed {
            chain.samples.iter().copied().rev().collect()
        } else {
            chain.samples.clone()
        };
        for pair in pts.windows(2) {
            out.push(BezierSegment {
                p0: pair[0],
                p1: pair[0],
                p2: pair[1],
                p3: pair[1],
            });
        }
    }
}

/// Returns `true` if the cubic Bezier segment is effectively a straight line segment.
pub fn is_straight_segment(seg: BezierSegment, tol: f64) -> bool {
    let d1 = point_line_distance(seg.p1, seg.p0, seg.p3);
    let d2 = point_line_distance(seg.p2, seg.p0, seg.p3);
    d1 <= tol && d2 <= tol
}

/// Adaptively flatten a cubic Bezier into a bounded polyline.
pub fn adaptive_flatten_bezier(seg: BezierSegment, tol: f64, out: &mut Vec<Point2D<f64>>) {
    flatten_rec(seg, tol, 0, out);
}

fn flatten_rec(seg: BezierSegment, tol: f64, depth: usize, out: &mut Vec<Point2D<f64>>) {
    if depth >= MAX_FLATTEN_DEPTH || is_straight_segment(seg, tol) {
        out.push(seg.p3);
        return;
    }
    let (left, right) = split_bezier_half(seg);
    flatten_rec(left, tol, depth + 1, out);
    flatten_rec(right, tol, depth + 1, out);
}

fn split_bezier_half(s: BezierSegment) -> (BezierSegment, BezierSegment) {
    let mid = |a: Point2D<f64>, b: Point2D<f64>| Point2D::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let m01 = mid(s.p0, s.p1);
    let m12 = mid(s.p1, s.p2);
    let m23 = mid(s.p2, s.p3);
    let m012 = mid(m01, m12);
    let m123 = mid(m12, m23);
    let m0123 = mid(m012, m123);
    (
        BezierSegment {
            p0: s.p0,
            p1: m01,
            p2: m012,
            p3: m0123,
        },
        BezierSegment {
            p0: m0123,
            p1: m123,
            p2: m23,
            p3: s.p3,
        },
    )
}

fn point_line_distance(p: Point2D<f64>, a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1.0e-18 {
        return p.distance(a);
    }
    ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len_sq.sqrt()
}
