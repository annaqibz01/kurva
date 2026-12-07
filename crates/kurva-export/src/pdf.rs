//! Deterministic single-page PDF 1.4 vector serializer with exact byte-offset xref table.

use std::fmt::Write as _;

use kurva_types::{BezierSegment, ColorRgb, VectorGraph};

use crate::geom::{chain_refs_to_segments, ordered_region_indices, validate_graph, y_up};
use crate::ExportError;

/// Serialize `graph` into deterministic single-page PDF 1.4 bytes.
pub fn render_pdf(graph: &VectorGraph) -> Result<Vec<u8>, ExportError> {
    validate_graph(graph)?;
    let stream = build_content_stream(graph);
    let mut pdf = Vec::with_capacity(512 + stream.len());
    pdf.extend_from_slice(b"%PDF-1.4\n");

    let mut offsets = [0usize; 4];

    offsets[0] = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets[1] = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    offsets[2] = pdf.len();
    let page_obj = format!(
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Contents 4 0 R >>\nendobj\n",
        graph.width, graph.height
    );
    pdf.extend_from_slice(page_obj.as_bytes());

    offsets[3] = pdf.len();
    let stream_header = format!("4 0 obj\n<< /Length {} >>\nstream\n", stream.len());
    pdf.extend_from_slice(stream_header.as_bytes());
    pdf.extend_from_slice(stream.as_bytes());
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_offset = pdf.len();
    let mut xref = String::from("xref\n0 5\n0000000000 65535 f \n");
    for off in offsets {
        let _ = writeln!(xref, "{off:010} 00000 n ");
    }
    let _ = write!(
        xref,
        "trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    );
    pdf.extend_from_slice(xref.as_bytes());
    Ok(pdf)
}

fn build_content_stream(graph: &VectorGraph) -> String {
    let mut s = String::new();
    if let Some(bg) = graph.bg_color {
        let (r, g, b) = rgb_f64(bg);
        let _ = writeln!(
            s,
            "{r:.4} {g:.4} {b:.4} rg 0 0 {} {} re f",
            graph.width, graph.height
        );
    }
    for r_idx in ordered_region_indices(graph) {
        let region = &graph.regions[r_idx];
        let outer = chain_refs_to_segments(graph, &region.outer);
        if outer.is_empty() {
            continue;
        }
        let (r, g, b) = rgb_f64(region.color);
        let _ = writeln!(s, "{r:.4} {g:.4} {b:.4} rg");
        emit_loop(&mut s, &outer, graph.height);
        for hole in &region.holes {
            let h_segs = chain_refs_to_segments(graph, hole);
            if !h_segs.is_empty() {
                emit_loop(&mut s, &h_segs, graph.height);
            }
        }
        writeln!(s, "f*").ok();
    }
    if graph.regions.is_empty() && !graph.chains.is_empty() {
        let _ = writeln!(s, "0.1000 0.1000 0.1000 RG 1.0 w");
        for chain in &graph.chains {
            if !chain.segments.is_empty() {
                emit_open_segments(&mut s, &chain.segments, graph.height);
                writeln!(s, "S").ok();
            }
        }
    }
    s
}

fn emit_loop(s: &mut String, segs: &[BezierSegment], height: usize) {
    emit_open_segments(s, segs, height);
    writeln!(s, "h").ok();
}

fn emit_open_segments(s: &mut String, segs: &[BezierSegment], height: usize) {
    if segs.is_empty() {
        return;
    }
    let first = segs[0].p0;
    let _ = writeln!(s, "{:.3} {:.3} m", first.x, y_up(first.y, height));
    for seg in segs {
        if seg.p0 == seg.p1 && seg.p2 == seg.p3 {
            let _ = writeln!(s, "{:.3} {:.3} l", seg.p3.x, y_up(seg.p3.y, height));
        } else {
            let _ = writeln!(
                s,
                "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c",
                seg.p1.x,
                y_up(seg.p1.y, height),
                seg.p2.x,
                y_up(seg.p2.y, height),
                seg.p3.x,
                y_up(seg.p3.y, height)
            );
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
    fn pdf_emits_valid_header_xref_offsets_and_eof() {
        let blue = ColorRgb::new(30, 90, 210);
        let seg = BezierSegment {
            p0: Point2D::new(10.0, 10.0),
            p1: Point2D::new(50.0, 20.0),
            p2: Point2D::new(80.0, 60.0),
            p3: Point2D::new(10.0, 10.0),
        };
        let g = VectorGraph {
            width: 100,
            height: 100,
            palette: vec![blue],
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
                color: blue,
                fill: FillStyle::Solid(blue),
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                holes: Vec::new(),
                signed_area: 500.0,
                parent_region: None,
                shape: None,
            }],
            upscale_factor: 1,
            bg_color: None,
            is_pixel_art: false,
            adaptive_mvc_lambda: None,
            estimated_qf: None,
        };
        let bytes = render_pdf(&g).expect("pdf");
        let text = String::from_utf8(bytes).expect("ascii pdf");
        assert!(text.starts_with("%PDF-1.4\n"));
        assert!(text.contains("/MediaBox [0 0 100 100]"));
        assert!(text.ends_with("%%EOF\n"));
        // Verify startxref points to actual "xref" byte offset
        let startxref_pos = text.rfind("startxref\n").unwrap();
        let offset_str = text[startxref_pos + 10..].lines().next().unwrap();
        let offset: usize = offset_str.parse().unwrap();
        assert_eq!(&text[offset..offset + 4], "xref");
    }
}
