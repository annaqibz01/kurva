//! Pure-Rust narrow-band / scanline raster coverage evaluator for real visRMSE critic feedback.

use kurva_types::{
    BezierSegment, ColorRgb, FitQualityReport, PathDiagnostic, Point2D, VectorGraph,
};

const MAX_FULL_RES_PIXELS: usize = 262_144;
const BEZIER_SUBDIVS: usize = 4;

/// Measured visual error between a fitted [`VectorGraph`] and the source RGBA raster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisualEval {
    pub vis_rmse: f64,
    pub max_residual: f64,
}

/// Evaluate real `visRMSE` and `max_residual` by scanline-rasterizing `graph` against `rgba_bytes`.
pub fn evaluate_graph_vis_rmse(graph: &VectorGraph, rgba_bytes: &[u8]) -> VisualEval {
    let (w, h) = (graph.width, graph.height);
    if w == 0 || h == 0 || rgba_bytes.len() < w.saturating_mul(h).saturating_mul(4) {
        return VisualEval {
            vis_rmse: 0.0,
            max_residual: 0.0,
        };
    }

    let step = ((w.saturating_mul(h)) / MAX_FULL_RES_PIXELS).isqrt().max(1);
    let sw = w.div_ceil(step);
    let sh = h.div_ceil(step);

    // Paint regions in canonical signed-area order (largest first, smaller/nested on top).
    let mut order: Vec<usize> = (0..graph.regions.len()).collect();
    order.sort_by(|&a, &b| {
        graph.regions[b]
            .signed_area
            .abs()
            .total_cmp(&graph.regions[a].signed_area.abs())
            .then_with(|| graph.regions[a].id.cmp(&graph.regions[b].id))
    });

    let mut rendered: Vec<Option<ColorRgb>> = vec![None; sw * sh];
    let mut row_xs: Vec<f64> = Vec::new();

    for r_idx in order {
        let region = &graph.regions[r_idx];
        let mut edges: Vec<(Point2D<f64>, Point2D<f64>)> = Vec::new();
        collect_cycle_edges(graph, &region.outer, &mut edges);
        for hole in &region.holes {
            collect_cycle_edges(graph, hole, &mut edges);
        }
        if edges.is_empty() {
            continue;
        }
        for sy in 0..sh {
            let py = (sy * step) as f64 + 0.5;
            row_xs.clear();
            for &(a, b) in &edges {
                if (a.y <= py && b.y > py) || (b.y <= py && a.y > py) {
                    let t = (py - a.y) / (b.y - a.y);
                    row_xs.push(a.x + t * (b.x - a.x));
                }
            }
            if row_xs.len() < 2 {
                continue;
            }
            row_xs.sort_by(f64::total_cmp);
            for pair in row_xs.as_chunks::<2>().0 {
                let x_start = ((pair[0] - 0.5).ceil().max(0.0) as usize).div_ceil(step);
                let x_end = ((pair[1] - 0.5).floor().max(-1.0) as isize + 1).max(0) as usize;
                let x_end_s = x_end.div_ceil(step).min(sw);
                for sx in x_start.min(sw)..x_end_s {
                    let px = (sx * step) as f64 + 0.5;
                    if px >= pair[0] && px <= pair[1] {
                        rendered[sy * sw + sx] = Some(region.color);
                    }
                }
            }
        }
    }

    let mut sq_sum = 0.0_f64;
    let mut max_res = 0.0_f64;
    let mut count = 0usize;
    for sy in 0..sh {
        let y = sy * step;
        for sx in 0..sw {
            let x = sx * step;
            let base = (y * w + x) * 4;
            if rgba_bytes[base + 3] == 0 && rendered[sy * sw + sx].is_none() {
                continue;
            }
            let pred = rendered[sy * sw + sx].unwrap_or(ColorRgb::new(0, 0, 0));
            let dr = (f64::from(pred.r) - f64::from(rgba_bytes[base])) / 255.0;
            let dg = (f64::from(pred.g) - f64::from(rgba_bytes[base + 1])) / 255.0;
            let db = (f64::from(pred.b) - f64::from(rgba_bytes[base + 2])) / 255.0;
            let px_sq = (dr * dr + dg * dg + db * db) / 3.0;
            sq_sum += px_sq;
            max_res = max_res.max(px_sq.sqrt());
            count += 1;
        }
    }

    let vis_rmse = if count > 0 {
        (sq_sum / count as f64).sqrt()
    } else {
        0.0
    };
    VisualEval {
        vis_rmse,
        max_residual: max_res,
    }
}

/// Build a [`FitQualityReport`] populated with real measured `visRMSE` / `max_residual`.
pub fn build_graph_report(
    graph: &VectorGraph,
    rgba_bytes: &[u8],
) -> (FitQualityReport, VisualEval) {
    let eval = evaluate_graph_vis_rmse(graph, rgba_bytes);
    let total_segments: usize = graph.chains.iter().map(|c| c.segments.len()).sum();
    let high_span = graph.chains.iter().filter(|c| c.segments.len() > 8).count();
    let excessive_span_ratio = if graph.chains.is_empty() {
        0.0
    } else {
        high_span as f64 / graph.chains.len() as f64
    };

    let mut path_diagnostics = Vec::with_capacity(graph.regions.len());
    let mut flagged_sliver_colors = Vec::new();
    for region in &graph.regions {
        let color_id = graph
            .palette
            .iter()
            .position(|&c| c == region.color)
            .and_then(|p| u8::try_from(p).ok())
            .unwrap_or(0);
        let seg_count: usize = region
            .outer
            .iter()
            .filter_map(|d| graph.chains.get(d.chain_id))
            .map(|c| c.segments.len().max(c.samples.len().saturating_sub(1)))
            .sum();
        let area = region.signed_area.abs();
        let perim: f64 = region
            .outer
            .iter()
            .filter_map(|d| graph.chains.get(d.chain_id))
            .map(|c| {
                c.samples
                    .windows(2)
                    .map(|w| w[0].distance(w[1]))
                    .sum::<f64>()
            })
            .sum();
        let is_sliver = area < 2.0 && perim > 8.0;
        if is_sliver && !flagged_sliver_colors.contains(&color_id) {
            flagged_sliver_colors.push(color_id);
        }
        path_diagnostics.push(PathDiagnostic {
            color_id,
            segment_count: seg_count,
            enclosed_area: area,
            perimeter: perim,
            span_density: if perim > 0.0 {
                seg_count as f64 / perim
            } else {
                0.0
            },
            is_thin_sliver: is_sliver,
        });
    }

    let report = FitQualityReport {
        path_diagnostics,
        total_segments,
        max_residual: eval.max_residual,
        vis_rmse: eval.vis_rmse,
        flagged_sliver_colors,
        excessive_span_ratio,
    };
    (report, eval)
}

fn collect_cycle_edges(
    graph: &VectorGraph,
    cycle: &[kurva_types::DirectedChainRef],
    out: &mut Vec<(Point2D<f64>, Point2D<f64>)>,
) {
    for dref in cycle {
        let Some(chain) = graph.chains.get(dref.chain_id) else {
            continue;
        };
        if !chain.segments.is_empty() {
            for &seg in &chain.segments {
                flatten_bezier(seg, out);
            }
        } else if chain.samples.len() >= 2 {
            for w in chain.samples.windows(2) {
                out.push((w[0], w[1]));
            }
        }
    }
}

fn flatten_bezier(seg: BezierSegment, out: &mut Vec<(Point2D<f64>, Point2D<f64>)>) {
    let mut prev = seg.p0;
    for k in 1..=BEZIER_SUBDIVS {
        let t = k as f64 / BEZIER_SUBDIVS as f64;
        let next = if k == BEZIER_SUBDIVS {
            seg.p3
        } else {
            seg.sample(t)
        };
        out.push((prev, next));
        prev = next;
    }
}

#[cfg(test)]
#[path = "visual_critic_tests.rs"]
mod tests;
