//! Deterministic ASCII DXF R12 / R2000 serializer in CAD Y-up coordinates.

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fmt::Write as _;

use kurva_types::{ColorRgb, CurvePrimitive, Point2D, VectorGraph};

use crate::geom::{
    adaptive_flatten_bezier, chain_refs_to_segments, is_straight_segment, ordered_region_indices,
    validate_graph, y_up,
};
use crate::{DxfVersion, ExportError};

const CHORD_TOLERANCE: f64 = 0.25;

/// Serialize `graph` into deterministic ASCII DXF (`R12` or `R2000`).
pub fn render_dxf(graph: &VectorGraph, version: DxfVersion) -> Result<String, ExportError> {
    validate_graph(graph)?;
    let mut out = String::new();
    let acad_ver = match version {
        DxfVersion::R12 => "AC1009",
        DxfVersion::R2000 => "AC1015",
    };

    writeln!(out, "0\nSECTION\n2\nHEADER").ok();
    writeln!(out, "9\n$ACADVER\n1\n{acad_ver}").ok();
    writeln!(
        out,
        "9\n$EXTMIN\n10\n0.0\n20\n0.0\n9\n$EXTMAX\n10\n{:.4}\n20\n{:.4}",
        graph.width as f64, graph.height as f64
    )
    .ok();
    writeln!(out, "0\nENDSEC").ok();

    write_tables_section(&mut out, graph);

    writeln!(out, "0\nSECTION\n2\nENTITIES").ok();
    for r_idx in ordered_region_indices(graph) {
        let region = &graph.regions[r_idx];
        let layer = layer_name(region.color);
        if try_emit_full_circle(&mut out, graph, r_idx, &layer) {
            continue;
        }
        let outer = chain_refs_to_segments(graph, &region.outer);
        emit_loop_entities(&mut out, &outer, graph.height, &layer, version);
        for hole in &region.holes {
            let h_segs = chain_refs_to_segments(graph, hole);
            emit_loop_entities(&mut out, &h_segs, graph.height, &layer, version);
        }
    }
    writeln!(out, "0\nENDSEC\n0\nEOF").ok();
    Ok(out)
}

fn write_tables_section(out: &mut String, graph: &VectorGraph) {
    let mut layers = BTreeSet::new();
    for region in &graph.regions {
        layers.insert(layer_name(region.color));
    }
    if layers.is_empty() {
        layers.insert("0".to_string());
    }
    writeln!(
        out,
        "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n{}",
        layers.len()
    )
    .ok();
    for layer in layers {
        writeln!(out, "0\nLAYER\n2\n{layer}\n70\n0\n62\n7\n6\nCONTINUOUS").ok();
    }
    writeln!(out, "0\nENDTAB\n0\nENDSEC").ok();
}

fn try_emit_full_circle(out: &mut String, graph: &VectorGraph, r_idx: usize, layer: &str) -> bool {
    let region = &graph.regions[r_idx];
    if region.outer.len() != 1 || !region.holes.is_empty() {
        return false;
    }
    let Some(chain) = graph
        .chains
        .iter()
        .find(|c| c.id == region.outer[0].chain_id)
    else {
        return false;
    };
    if chain.primitives.len() != 1 {
        return false;
    }
    if let CurvePrimitive::CircularArc {
        center,
        radius,
        sweep_angle,
        ..
    } = chain.primitives[0]
    {
        if radius.is_finite() && radius > 1.0e-6 && sweep_angle.abs() >= 2.0 * PI - 1.0e-4 {
            let cy = y_up(center.y, graph.height);
            writeln!(
                out,
                "0\nCIRCLE\n8\n{layer}\n10\n{:.4}\n20\n{:.4}\n40\n{radius:.4}",
                center.x, cy
            )
            .ok();
            return true;
        }
    }
    false
}

fn emit_loop_entities(
    out: &mut String,
    segs: &[kurva_types::BezierSegment],
    height: usize,
    layer: &str,
    version: DxfVersion,
) {
    if segs.is_empty() {
        return;
    }
    if segs.iter().all(|s| is_straight_segment(*s, 1.0e-4)) {
        for s in segs {
            writeln!(
                out,
                "0\nLINE\n8\n{layer}\n10\n{:.4}\n20\n{:.4}\n11\n{:.4}\n21\n{:.4}",
                s.p0.x,
                y_up(s.p0.y, height),
                s.p3.x,
                y_up(s.p3.y, height)
            )
            .ok();
        }
        return;
    }

    let mut pts: Vec<Point2D<f64>> = vec![segs[0].p0];
    for seg in segs {
        adaptive_flatten_bezier(*seg, CHORD_TOLERANCE, &mut pts);
    }
    if pts.len() < 2 {
        return;
    }
    match version {
        DxfVersion::R2000 => {
            writeln!(out, "0\nLWPOLYLINE\n8\n{layer}\n90\n{}\n70\n1", pts.len()).ok();
            for pt in pts {
                writeln!(out, "10\n{:.4}\n20\n{:.4}", pt.x, y_up(pt.y, height)).ok();
            }
        }
        DxfVersion::R12 => {
            writeln!(out, "0\nPOLYLINE\n8\n{layer}\n66\n1\n70\n1").ok();
            for pt in pts {
                writeln!(
                    out,
                    "0\nVERTEX\n8\n{layer}\n10\n{:.4}\n20\n{:.4}",
                    pt.x,
                    y_up(pt.y, height)
                )
                .ok();
            }
            writeln!(out, "0\nSEQEND\n8\n{layer}").ok();
        }
    }
}

fn layer_name(color: ColorRgb) -> String {
    format!("COLOR_{:02X}{:02X}{:02X}", color.r, color.g, color.b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_types::{
        BezierSegment, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion,
    };

    fn sample_graph() -> VectorGraph {
        let red = ColorRgb::new(220, 40, 40);
        let p0 = Point2D::new(10.0, 10.0);
        let p1 = Point2D::new(90.0, 10.0);
        let p2 = Point2D::new(90.0, 90.0);
        let seg = |a: Point2D<f64>, b: Point2D<f64>| BezierSegment {
            p0: a,
            p1: a,
            p2: b,
            p3: b,
        };
        VectorGraph {
            width: 100,
            height: 100,
            palette: vec![red],
            nodes: vec![GraphNode {
                id: 0,
                pos: p0,
                valence: 2,
                is_canvas_edge: false,
                pinned: true,
            }],
            chains: vec![GraphChain {
                id: 0,
                start_node: 0,
                end_node: 0,
                samples: vec![p0, p1, p2, p0],
                segments: vec![seg(p0, p1), seg(p1, p2), seg(p2, p0)],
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
                color: red,
                fill: FillStyle::Solid(red),
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                holes: Vec::new(),
                signed_area: 3200.0,
                parent_region: None,
                shape: None,
            }],
            upscale_factor: 1,
            bg_color: None,
            is_pixel_art: false,
            adaptive_mvc_lambda: None,
            estimated_qf: None,
        }
    }

    #[test]
    fn dxf_emits_valid_r2000_and_r12_sections() {
        let g = sample_graph();
        let dxf2000 = render_dxf(&g, DxfVersion::R2000).expect("dxf r2000");
        assert!(dxf2000.contains("AC1015"));
        assert!(dxf2000.contains("COLOR_DC2828"));
        assert!(dxf2000.contains("ENTITIES"));
        assert!(dxf2000.ends_with("0\nEOF\n"));

        let dxf12 = render_dxf(&g, DxfVersion::R12).expect("dxf r12");
        assert!(dxf12.contains("AC1009"));
        assert!(dxf12.ends_with("0\nEOF\n"));
    }
}
