//! Pure Safe Rust SVG `<linearGradient>` and `<radialGradient>` serializer.

use std::io::Write;

use kurva_types::{DirectedChainRef, FillStyle, GraphRegion, VectorGraph};

use crate::gradient_oklab::expand_oklab_stops;
use crate::SvgError;

pub(crate) fn write_gradient_svg<W: Write>(
    writer: &mut W,
    graph: &VectorGraph,
    prec: usize,
) -> Result<(), SvgError> {
    writeln!(
        writer,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" width=\"{}\" height=\"{}\">",
        graph.width, graph.height, graph.width, graph.height
    )?;

    let mut order: Vec<usize> = (0..graph.regions.len()).collect();
    order.sort_by(|&a, &b| {
        graph.regions[b]
            .signed_area
            .abs()
            .total_cmp(&graph.regions[a].signed_area.abs())
            .then_with(|| graph.regions[a].id.cmp(&graph.regions[b].id))
    });

    let mut grad_ids: Vec<Option<String>> = vec![None; graph.regions.len()];
    let mut defs = Vec::new();
    for &r_idx in &order {
        match &graph.regions[r_idx].fill {
            FillStyle::LinearGradient {
                start,
                end,
                stops,
                opacity,
            } => {
                let id = format!("g{}", defs.len());
                defs.push(format_linear_def(&id, *start, *end, stops, *opacity, prec));
                grad_ids[r_idx] = Some(id);
            }
            FillStyle::RadialGradient {
                center,
                radius,
                stops,
                opacity,
            } => {
                let id = format!("g{}", defs.len());
                defs.push(format_radial_def(
                    &id, *center, *radius, stops, *opacity, prec,
                ));
                grad_ids[r_idx] = Some(id);
            }
            FillStyle::Solid(_) => {}
        }
    }

    if !defs.is_empty() {
        writeln!(writer, "  <defs>")?;
        for def in &defs {
            writeln!(writer, "{def}")?;
        }
        writeln!(writer, "  </defs>")?;
    }

    for &r_idx in &order {
        let region = &graph.regions[r_idx];
        let d = format_region_d(graph, region, prec);
        if d.is_empty() {
            continue;
        }
        let fill_attr = match &grad_ids[r_idx] {
            Some(id) => format!("url(#{id})"),
            None => format!(
                "#{:02x}{:02x}{:02x}",
                region.color.r, region.color.g, region.color.b
            ),
        };
        let rule = if region.holes.is_empty() {
            ""
        } else {
            " fill-rule=\"evenodd\""
        };
        writeln!(writer, "  <path d=\"{d}\" fill=\"{fill_attr}\"{rule}/>")?;
    }
    writeln!(writer, "</svg>")?;
    Ok(())
}

fn format_linear_def(
    id: &str,
    start: kurva_types::Point2D<f64>,
    end: kurva_types::Point2D<f64>,
    stops: &[(f64, kurva_types::ColorRgb)],
    opacity: f64,
    prec: usize,
) -> String {
    let mut s = format!(
        "    <linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"{:.prec$}\" y1=\"{:.prec$}\" x2=\"{:.prec$}\" y2=\"{:.prec$}\">",
        start.x, start.y, end.x, end.y
    );
    let expanded = expand_oklab_stops(stops);
    for &(off, c) in &expanded {
        s.push_str(&format!(
            "\n      <stop offset=\"{:.3}\" stop-color=\"#{:02x}{:02x}{:02x}\" stop-opacity=\"{:.3}\"/>",
            off.clamp(0.0, 1.0),
            c.r,
            c.g,
            c.b,
            opacity.clamp(0.0, 1.0)
        ));
    }
    s.push_str("\n    </linearGradient>");
    s
}

fn format_radial_def(
    id: &str,
    center: kurva_types::Point2D<f64>,
    radius: f64,
    stops: &[(f64, kurva_types::ColorRgb)],
    opacity: f64,
    prec: usize,
) -> String {
    let mut s = format!(
        "    <radialGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" cx=\"{:.prec$}\" cy=\"{:.prec$}\" r=\"{:.prec$}\">",
        center.x, center.y, radius.max(0.1)
    );
    let expanded = expand_oklab_stops(stops);
    for &(off, c) in &expanded {
        s.push_str(&format!(
            "\n      <stop offset=\"{:.3}\" stop-color=\"#{:02x}{:02x}{:02x}\" stop-opacity=\"{:.3}\"/>",
            off.clamp(0.0, 1.0),
            c.r,
            c.g,
            c.b,
            opacity.clamp(0.0, 1.0)
        ));
    }
    s.push_str("\n    </radialGradient>");
    s
}

fn format_region_d(graph: &VectorGraph, region: &GraphRegion, prec: usize) -> String {
    let mut d = String::new();
    append_cycle_d(graph, &region.outer, prec, &mut d);
    for hole in &region.holes {
        append_cycle_d(graph, hole, prec, &mut d);
    }
    d
}

fn append_cycle_d(graph: &VectorGraph, cycle: &[DirectedChainRef], prec: usize, out: &mut String) {
    let mut started = false;
    for dref in cycle {
        let chain = &graph.chains[dref.chain_id];
        if !chain.segments.is_empty() {
            let iter: Box<dyn Iterator<Item = kurva_types::BezierSegment>> = if dref.reversed {
                Box::new(
                    chain
                        .segments
                        .iter()
                        .rev()
                        .copied()
                        .map(kurva_types::reverse_bezier),
                )
            } else {
                Box::new(chain.segments.iter().copied())
            };
            for seg in iter {
                if !started {
                    out.push_str(&format!("M{:.prec$},{:.prec$}", seg.p0.x, seg.p0.y));
                    started = true;
                }
                out.push_str(&format!(
                    " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                    seg.p1.x, seg.p1.y, seg.p2.x, seg.p2.y, seg.p3.x, seg.p3.y
                ));
            }
        } else if chain.samples.len() >= 2 {
            let pts: Vec<_> = if dref.reversed {
                chain.samples.iter().rev().copied().collect()
            } else {
                chain.samples.clone()
            };
            if !started {
                out.push_str(&format!("M{:.prec$},{:.prec$}", pts[0].x, pts[0].y));
                started = true;
            }
            for pt in &pts[1..] {
                out.push_str(&format!(" L{:.prec$},{:.prec$}", pt.x, pt.y));
            }
        }
    }
    if started {
        out.push('Z');
    }
}
