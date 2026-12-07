//! Deterministic DSC-compliant Encapsulated PostScript (EPS 3.0) serializer.

use std::fmt::Write as _;

use kurva_types::{BezierSegment, ColorRgb, VectorGraph};

use crate::geom::{chain_refs_to_segments, ordered_region_indices, validate_graph, y_up};
use crate::ExportError;

/// Serialize `graph` into deterministic DSC-compliant EPS 3.0.
pub fn render_eps(graph: &VectorGraph) -> Result<String, ExportError> {
    validate_graph(graph)?;
    let mut out = String::new();
    writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0").ok();
    writeln!(out, "%%Creator: kurva-export").ok();
    writeln!(out, "%%BoundingBox: 0 0 {} {}", graph.width, graph.height).ok();
    writeln!(out, "%%LanguageLevel: 2").ok();
    writeln!(out, "%%Pages: 1").ok();
    writeln!(out, "%%EndComments").ok();

    if let Some(bg) = graph.bg_color {
        let (r, g, b) = rgb_f64(bg);
        writeln!(
            out,
            "{r:.4} {g:.4} {b:.4} setrgbcolor\nnewpath\n0 0 moveto\n{} 0 lineto\n{} {} lineto\n0 {} lineto\nclosepath\neofill",
            graph.width, graph.width, graph.height, graph.height
        )
        .ok();
    }

    for r_idx in ordered_region_indices(graph) {
        let region = &graph.regions[r_idx];
        let outer = chain_refs_to_segments(graph, &region.outer);
        if outer.is_empty() {
            continue;
        }
        let (r, g, b) = rgb_f64(region.color);
        writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor\nnewpath").ok();
        emit_loop(&mut out, &outer, graph.height);
        for hole in &region.holes {
            let h_segs = chain_refs_to_segments(graph, hole);
            if !h_segs.is_empty() {
                emit_loop(&mut out, &h_segs, graph.height);
            }
        }
        writeln!(out, "eofill").ok();
    }

    if graph.regions.is_empty() && !graph.chains.is_empty() {
        writeln!(out, "0.1000 0.1000 0.1000 setrgbcolor\n1.0 setlinewidth").ok();
        for chain in &graph.chains {
            if !chain.segments.is_empty() {
                writeln!(out, "newpath").ok();
                emit_open_segments(&mut out, &chain.segments, graph.height);
                writeln!(out, "stroke").ok();
            }
        }
    }

    writeln!(out, "showpage\n%%EOF").ok();
    Ok(out)
}

fn emit_loop(out: &mut String, segs: &[BezierSegment], height: usize) {
    emit_open_segments(out, segs, height);
    writeln!(out, "closepath").ok();
}

fn emit_open_segments(out: &mut String, segs: &[BezierSegment], height: usize) {
    if segs.is_empty() {
        return;
    }
    let first = segs[0].p0;
    writeln!(out, "{:.3} {:.3} moveto", first.x, y_up(first.y, height)).ok();
    for seg in segs {
        if seg.p0 == seg.p1 && seg.p2 == seg.p3 {
            writeln!(out, "{:.3} {:.3} lineto", seg.p3.x, y_up(seg.p3.y, height)).ok();
        } else {
            writeln!(
                out,
                "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} curveto",
                seg.p1.x,
                y_up(seg.p1.y, height),
                seg.p2.x,
                y_up(seg.p2.y, height),
                seg.p3.x,
                y_up(seg.p3.y, height)
            )
            .ok();
        }
    }
}

fn rgb_f64(c: ColorRgb) -> (f64, f64, f64) {
    (
        f64::from(c.r) / 255.0,
        f64::from(c.g) / 255.0,
        f64::from(c.b) / 255.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_types::{DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, Point2D};

    #[test]
    fn eps_emits_dsc_header_bounding_box_and_eof() {
        let green = ColorRgb::new(40, 180, 70);
        let seg = BezierSegment {
            p0: Point2D::new(10.0, 10.0),
            p1: Point2D::new(40.0, 10.0),
            p2: Point2D::new(40.0, 60.0),
            p3: Point2D::new(10.0, 10.0),
        };
        let g = VectorGraph {
            width: 120,
            height: 80,
            palette: vec![green],
            nodes: vec![GraphNode {
                id: 0,
                pos: seg.p0,
                valence: 2,
                is_canvas_edge: false,
                pinned: true,
            }],
            chains: vec![GraphChain {
                id: 0,
                start_node: 0,
                end_node: 0,
                samples: vec![seg.p0, seg.p3],
                segments: vec![seg],
                primitives: Vec::new(),
                left_region: Some(0),
                right_region: None,
                is_corner_start: true,
                is_corner_end: true,
                stroke_width: None,
                inflection_indices: Vec::new(),
            }],
            regions: vec![GraphRegion {
                id: 0,
                color: green,
                fill: FillStyle::Solid(green),
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                holes: Vec::new(),
                signed_area: 300.0,
                parent_region: None,
                shape: None,
            }],
            upscale_factor: 1,
            bg_color: None,
            is_pixel_art: false,
            adaptive_mvc_lambda: None,
            estimated_qf: None,
        };
        let eps = render_eps(&g).expect("eps");
        assert!(eps.starts_with("%!PS-Adobe-3.0 EPSF-3.0\n"));
        assert!(eps.contains("%%BoundingBox: 0 0 120 80"));
        assert!(eps.contains("curveto"));
        assert!(eps.contains("eofill"));
        assert!(eps.ends_with("showpage\n%%EOF\n"));
    }
}
