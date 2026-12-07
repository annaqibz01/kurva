//! Exact SVG `<circle>`, `<ellipse>`, and `<rect rx="...">` element emission.

use std::fmt::Write as _;

use kurva_types::{BezierSegment, GraphRegion, RecognizedShape, VectorGraph};

/// Emit an exact SVG shape element (`<circle>`, `<ellipse>`, `<rect rx="...">`) for a
/// hole-free single-chain `region` when its fitted segments match the recognized primitive.
pub fn try_format_region_primitive(
    graph: &VectorGraph,
    region: &GraphRegion,
    prec: usize,
) -> Option<String> {
    if !region.holes.is_empty() || region.outer.len() != 1 {
        return None;
    }
    let shape = region.shape?;
    let chain = graph
        .chains
        .iter()
        .find(|c| c.id == region.outer[0].chain_id)?;
    let segs = &chain.segments;
    if segs.is_empty() {
        return None;
    }
    let hex = format!(
        "#{:02x}{:02x}{:02x}",
        region.color.r, region.color.g, region.color.b
    );
    match shape {
        RecognizedShape::Circle => format_circle(segs, &hex, prec),
        RecognizedShape::Ellipse => format_ellipse(segs, &hex, prec),
        RecognizedShape::RoundedRect => format_rounded_rect(segs, &hex, prec),
        _ => None,
    }
}

fn format_circle(segs: &[BezierSegment], fill: &str, prec: usize) -> Option<String> {
    if segs.len() != 4 {
        return None;
    }
    let (min_x, max_x, min_y, max_y) = segs_bbox(segs);
    let (rx, ry) = (0.5 * (max_x - min_x), 0.5 * (max_y - min_y));
    let r = 0.5 * (rx + ry);
    if r < 1.0 || (rx - ry).abs() > 0.05 {
        return None;
    }
    let (cx, cy) = (0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
    let mut out = String::new();
    let _ = write!(
        out,
        "<circle cx=\"{cx:.prec$}\" cy=\"{cy:.prec$}\" r=\"{r:.prec$}\" fill=\"{fill}\"/>"
    );
    Some(out)
}

fn format_ellipse(segs: &[BezierSegment], fill: &str, prec: usize) -> Option<String> {
    if segs.len() != 4 {
        return None;
    }
    let (min_x, max_x, min_y, max_y) = segs_bbox(segs);
    let (rx, ry) = (0.5 * (max_x - min_x), 0.5 * (max_y - min_y));
    if rx < 1.0 || ry < 1.0 {
        return None;
    }
    let (cx, cy) = (0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
    let mut out = String::new();
    let _ = write!(
        out,
        "<ellipse cx=\"{cx:.prec$}\" cy=\"{cy:.prec$}\" rx=\"{rx:.prec$}\" ry=\"{ry:.prec$}\" fill=\"{fill}\"/>"
    );
    Some(out)
}

fn format_rounded_rect(segs: &[BezierSegment], fill: &str, prec: usize) -> Option<String> {
    if segs.len() != 8 {
        return None;
    }
    let (min_x, max_x, min_y, max_y) = segs_bbox(segs);
    let (w, h) = (max_x - min_x, max_y - min_y);
    if w < 2.0 || h < 2.0 {
        return None;
    }
    let rx = segs
        .iter()
        .filter(|s| (s.p0.x - s.p3.x).abs() > 0.1 && (s.p0.y - s.p3.y).abs() > 0.1)
        .map(|s| (s.p0.x - s.p3.x).abs().min((s.p0.y - s.p3.y).abs()))
        .next()?;
    let mut out = String::new();
    let _ = write!(
        out,
        "<rect x=\"{min_x:.prec$}\" y=\"{min_y:.prec$}\" width=\"{w:.prec$}\" height=\"{h:.prec$}\" rx=\"{rx:.prec$}\" fill=\"{fill}\"/>"
    );
    Some(out)
}

fn segs_bbox(segs: &[BezierSegment]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in segs {
        for p in [s.p0, s.p3] {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
    }
    (min_x, max_x, min_y, max_y)
}
