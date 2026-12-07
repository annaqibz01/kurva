//! Native SVG arc (`A`) and Bezier/polyline path-data emission.

use std::fmt::Write as _;

use kurva_types::{
    BezierSegment, CurvePrimitive, DirectedChainRef, GraphChain, Point2D, VectorGraph,
};

use crate::arc_primitives::{append_primitives, ensure_move, has_usable_arc};

/// Returns `true` if any chain in `graph` carries a circular or elliptical arc primitive.
pub fn graph_has_arc_primitives(graph: &VectorGraph) -> bool {
    graph.chains.iter().any(|c| {
        c.primitives.iter().any(|p| {
            matches!(
                p,
                CurvePrimitive::CircularArc { .. } | CurvePrimitive::EllipticalArc { .. }
            )
        })
    })
}

/// Format a closed loop of [`BezierSegment`]s as `M... C... Z`.
pub fn format_segments_loop(segs: &[BezierSegment], prec: usize) -> String {
    if segs.is_empty() {
        return String::new();
    }
    let first = segs[0].p0;
    let mut d = String::new();
    let _ = write!(d, "M{:.prec$},{:.prec$}", first.x, first.y);
    for seg in segs {
        let _ = write!(
            d,
            " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
            seg.p1.x, seg.p1.y, seg.p2.x, seg.p2.y, seg.p3.x, seg.p3.y
        );
    }
    d.push('Z');
    d
}

/// Format a closed loop of directed chain references, emitting native `A` commands for arc primitives.
pub fn format_directed_loop(graph: &VectorGraph, refs: &[DirectedChainRef], prec: usize) -> String {
    let mut d = String::new();
    let mut started = false;
    for cref in refs {
        let Some(chain) = graph.chains.iter().find(|c| c.id == cref.chain_id) else {
            continue;
        };
        if !chain.primitives.is_empty() && has_usable_arc(&chain.primitives) {
            append_primitives(chain, cref.reversed, prec, &mut started, &mut d);
        } else if !chain.segments.is_empty() {
            append_beziers(chain, cref.reversed, prec, &mut started, &mut d);
        } else if chain.samples.len() >= 2 {
            append_samples(chain, cref.reversed, prec, &mut started, &mut d);
        }
    }
    if started {
        d.push('Z');
    }
    d
}

/// Format a single open [`GraphChain`] path string for stroke or gap-filler emission.
pub fn format_chain_d(chain: &GraphChain, prec: usize) -> String {
    let mut d = String::new();
    let mut started = false;
    if !chain.primitives.is_empty() && has_usable_arc(&chain.primitives) {
        append_primitives(chain, false, prec, &mut started, &mut d);
        return d;
    }
    if !chain.segments.is_empty() {
        append_beziers(chain, false, prec, &mut started, &mut d);
        return d;
    }
    if chain.samples.len() >= 2 {
        append_samples(chain, false, prec, &mut started, &mut d);
    }
    d
}

fn append_beziers(
    chain: &GraphChain,
    reversed: bool,
    prec: usize,
    started: &mut bool,
    d: &mut String,
) {
    if reversed {
        for seg in chain.segments.iter().rev() {
            let s = kurva_types::reverse_bezier(*seg);
            ensure_move(s.p0, prec, started, d);
            let _ = write!(
                d,
                " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                s.p1.x, s.p1.y, s.p2.x, s.p2.y, s.p3.x, s.p3.y
            );
        }
    } else {
        for seg in &chain.segments {
            ensure_move(seg.p0, prec, started, d);
            let _ = write!(
                d,
                " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                seg.p1.x, seg.p1.y, seg.p2.x, seg.p2.y, seg.p3.x, seg.p3.y
            );
        }
    }
}

fn append_samples(
    chain: &GraphChain,
    reversed: bool,
    prec: usize,
    started: &mut bool,
    d: &mut String,
) {
    let iter: Box<dyn Iterator<Item = &Point2D<f64>>> = if reversed {
        Box::new(chain.samples.iter().rev())
    } else {
        Box::new(chain.samples.iter())
    };
    for pt in iter {
        if !*started {
            ensure_move(*pt, prec, started, d);
        } else {
            let _ = write!(d, " L{:.prec$},{:.prec$}", pt.x, pt.y);
        }
    }
}
