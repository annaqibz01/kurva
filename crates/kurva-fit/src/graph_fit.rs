//! Single-pass shared-chain curve fitting on [`VectorGraph`].

use crate::curve::reverse_segment;
use crate::{circle, decompose, ellipse, network, rounded_rect, FitError};
use kurva_types::{
    BezierSegment, CurvePrimitive, GraphChain, Point2D, RecognizedShape, VectorGraph,
};

/// Fit every canonical [`GraphChain`] once, storing fitted Beziers and primitives.
pub fn fit_graph(graph: &VectorGraph, error_threshold: f64) -> Result<VectorGraph, FitError> {
    if !error_threshold.is_finite() || error_threshold <= 0.0 {
        return Err(FitError::InvalidThreshold(error_threshold));
    }
    for n in &graph.nodes {
        if !n.pos.x.is_finite() || !n.pos.y.is_finite() {
            return Err(FitError::Internal("non-finite node position".to_string()));
        }
    }
    for (index, c) in graph.chains.iter().enumerate() {
        if c.samples.len() < 2 {
            return Err(FitError::DegeneratePolyline {
                index,
                points: c.samples.len(),
            });
        }
        if !c.samples.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
            return Err(FitError::Internal(format!(
                "chain {index} contains non-finite sample"
            )));
        }
    }

    let mut out = graph.clone();
    if out.is_pixel_art {
        for chain in &mut out.chains {
            chain.segments = chain
                .samples
                .windows(2)
                .map(|w| {
                    let (a, b) = (w[0], w[1]);
                    BezierSegment {
                        p0: a,
                        p1: Point2D::new(a.x + (b.x - a.x) / 3.0, a.y + (b.y - a.y) / 3.0),
                        p2: Point2D::new(
                            a.x + 2.0 * (b.x - a.x) / 3.0,
                            a.y + 2.0 * (b.y - a.y) / 3.0,
                        ),
                        p3: b,
                    }
                })
                .collect();
            chain.primitives = segments_to_primitives(&chain.segments);
        }
        return Ok(out);
    }
    let mut chain_shapes: Vec<Option<RecognizedShape>> = vec![None; out.chains.len()];

    for (chain, shape_slot) in out.chains.iter_mut().zip(chain_shapes.iter_mut()) {
        let (segments, shape) = fit_one_chain(chain, error_threshold)?;
        chain.segments = segments;
        *shape_slot = shape;
    }

    crate::contrast_fairing::fair_low_contrast_chains(&mut out);
    crate::parallel_stroke::fair_parallel_strokes(&mut out);
    crate::symmetry_snap::snap_bilateral_symmetry(&mut out, None);
    crate::extrema_anchor::reanchor_graph_extrema(&mut out);
    crate::globfit_2d::solve_globfit_2d(&mut out);

    for (idx, chain) in out.chains.iter_mut().enumerate() {
        let is_straight =
            !chain.segments.is_empty() && chain.segments.iter().all(|&s| is_collinear_bezier(s));
        chain.primitives = if chain_shapes[idx].is_some() || is_straight {
            segments_to_primitives(&chain.segments)
        } else {
            Vec::new()
        };
    }

    for region in &mut out.regions {
        if region.outer.len() == 1 {
            region.shape = chain_shapes[region.outer[0].chain_id];
        }
    }

    Ok(out)
}

fn fit_one_chain(
    chain: &GraphChain,
    eps: f64,
) -> Result<(Vec<BezierSegment>, Option<RecognizedShape>), FitError> {
    let is_closed_ring = chain.start_node == chain.end_node && chain.samples.len() >= 4;
    if is_closed_ring {
        let prim_eps = eps * 0.65;
        if let Some(segs) = circle::fit_closed_circle(&chain.samples, prim_eps) {
            return Ok((segs, Some(RecognizedShape::Circle)));
        }
        if let Some(segs) = ellipse::fit_closed_ellipse(&chain.samples, prim_eps) {
            return Ok((segs, Some(RecognizedShape::Ellipse)));
        }
        if let Some(segs) = rounded_rect::fit_rounded_rect(&chain.samples, prim_eps) {
            return Ok((segs, Some(RecognizedShape::RoundedRect)));
        }
        let segs = network::fit_periodic_ring(&chain.samples, eps)?;
        return Ok((segs, None));
    }

    // Canonicalize open chain orientation so reversing a GraphChain before fit_graph
    // yields bit-identical reversed BezierSegments.
    let (canonical, flipped) = canonicalize_samples(&chain.samples);
    let mut inflections: Vec<usize> = if flipped {
        let n = chain.samples.len();
        chain
            .inflection_indices
            .iter()
            .filter_map(|&idx| (idx < n).then_some(n - 1 - idx))
            .collect()
    } else {
        chain.inflection_indices.clone()
    };
    inflections.sort_unstable();
    inflections.dedup();
    let mut segs = decompose::fit_mixed_chain_with_inflections(&canonical, &inflections, eps)?;
    if flipped {
        segs = segs.into_iter().rev().map(reverse_segment).collect();
    }
    Ok((segs, None))
}

fn canonicalize_samples(pts: &[Point2D<f64>]) -> (Vec<Point2D<f64>>, bool) {
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[n - 1 - i];
        let cmp = a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y));
        if cmp.is_lt() {
            return (pts.to_vec(), false);
        }
        if cmp.is_gt() {
            let mut rev = pts.to_vec();
            rev.reverse();
            return (rev, true);
        }
    }
    (pts.to_vec(), false)
}

pub(crate) fn segments_to_primitives(segments: &[BezierSegment]) -> Vec<CurvePrimitive> {
    segments
        .iter()
        .map(|&seg| {
            if is_collinear_bezier(seg) {
                CurvePrimitive::Line {
                    start: seg.p0,
                    end: seg.p3,
                }
            } else {
                CurvePrimitive::CubicBezier(seg)
            }
        })
        .collect()
}

pub(crate) fn is_collinear_bezier(s: BezierSegment) -> bool {
    let (dx, dy) = (s.p3.x - s.p0.x, s.p3.y - s.p0.y);
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1.0e-12 {
        return true;
    }
    let d1 = ((s.p1.x - s.p0.x) * dy - (s.p1.y - s.p0.y) * dx).abs() / len;
    let d2 = ((s.p2.x - s.p0.x) * dy - (s.p2.y - s.p0.y) * dx).abs() / len;
    d1 <= 1.0e-6 && d2 <= 1.0e-6
}

#[cfg(test)]
#[path = "graph_fit_tests.rs"]
mod tests;
