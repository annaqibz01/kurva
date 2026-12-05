//! Subpath emission: quantized segments into minimal path data.
//!
//! A `VectorPath` is one continuous subpath: consecutive segments chain
//! `p3 -> p0`, so the pen doubles as the start of the next segment and the
//! shared edge is quantized exactly once. A discontinuity in `p0` starts a
//! new subpath rather than bridging the gap.

use kurva_types::{ColorRgb, VectorPath};

use crate::ascii::IntToFixedASCII;
use crate::digits::number_len;
use crate::grammar::{self, Command, Form, GrammarContext};
use crate::lattice::{Lattice, LatticePoint};
use crate::segment::Segment;

/// Emits one compound `<path>` holding every subpath that shares `fill`.
pub(crate) fn emit_compound(
    out: &mut IntToFixedASCII,
    paths: &[&VectorPath],
    fill: ColorRgb,
    lattice: Lattice,
) {
    let non_empty: Vec<&VectorPath> = paths
        .iter()
        .copied()
        .filter(|p| !p.segments.is_empty())
        .collect();
    if non_empty.is_empty() {
        return;
    }

    out.push_bytes(b"<path d=\"");
    let ordered = if non_empty.len() > 2 {
        order_subpaths_nearest(&non_empty, lattice)
    } else {
        non_empty
    };

    let allow_rel_move = ordered.len() > 2;
    let mut prev_pen: Option<LatticePoint> = None;
    for path in ordered {
        prev_pen = emit_subpath_with_pen(out, path, lattice, prev_pen, allow_rel_move);
    }
    out.push_bytes(b"\" fill=\"");
    out.push_hex(fill);
    out.push_bytes(b"\" fill-rule=\"nonzero\"/>");
}

fn order_subpaths_nearest<'a>(paths: &[&'a VectorPath], lattice: Lattice) -> Vec<&'a VectorPath> {
    let starts: Vec<LatticePoint> = paths
        .iter()
        .map(|p| {
            let first = p.segments[0].p0;
            lattice.point(first.x, first.y)
        })
        .collect();
    let ends: Vec<LatticePoint> = paths
        .iter()
        .map(|p| {
            if p.is_closed {
                let first = p.segments[0].p0;
                lattice.point(first.x, first.y)
            } else {
                let last = p.segments[p.segments.len() - 1].p3;
                lattice.point(last.x, last.y)
            }
        })
        .collect();

    let n = paths.len();
    let mut used = vec![false; n];
    let mut out = Vec::with_capacity(n);
    used[0] = true;
    out.push(paths[0]);
    let mut pen = ends[0];

    for _ in 1..n {
        let mut best_idx = 0;
        let mut best_d2 = i128::MAX;
        for j in 0..n {
            if used[j] {
                continue;
            }
            let dx = i128::from(starts[j].x) - i128::from(pen.x);
            let dy = i128::from(starts[j].y) - i128::from(pen.y);
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = j;
            }
        }
        used[best_idx] = true;
        out.push(paths[best_idx]);
        pen = ends[best_idx];
    }
    out
}

#[cfg(test)]
fn emit_subpath(out: &mut IntToFixedASCII, path: &VectorPath, lattice: Lattice) {
    emit_subpath_with_pen(out, path, lattice, None, false);
}

fn emit_subpath_with_pen(
    out: &mut IntToFixedASCII,
    path: &VectorPath,
    lattice: Lattice,
    prev_pen: Option<LatticePoint>,
    allow_rel_move: bool,
) -> Option<LatticePoint> {
    let first = path.segments.first()?;
    let mut origin = lattice.point(first.p0.x, first.p0.y);
    let mut context = GrammarContext::new(origin);
    begin_subpath(out, &mut context, origin, prev_pen, allow_rel_move, lattice);

    let last_index = path.segments.len().saturating_sub(1);
    let mut pending_line: Option<(LatticePoint, LatticePoint)> = None;

    for (index, raw) in path.segments.iter().enumerate() {
        let declared = lattice.point(raw.p0.x, raw.p0.y);
        let logical_pen = pending_line.map_or_else(|| context.pen(), |(_, end)| end);
        if declared != logical_pen {
            if let Some((start, end)) = pending_line.take() {
                let seg = straight_segment(start, end);
                emit_segment(out, &mut context, &seg, lattice);
            }
            let pen_before = Some(context.pen());
            origin = declared;
            context = GrammarContext::new(origin);
            begin_subpath(out, &mut context, origin, pen_before, false, lattice);
        }

        let current_pen = pending_line.map_or_else(|| context.pen(), |(_, end)| end);
        let segment = Segment {
            start: current_pen,
            first: lattice.point(raw.p1.x, raw.p1.y),
            second: lattice.point(raw.p2.x, raw.p2.y),
            end: lattice.point(raw.p3.x, raw.p3.y),
        };
        let closing = path.is_closed && index == last_index;

        if path.segments.len() > 1 && segment.is_zero_degenerate(lattice) {
            if closing {
                if let Some((start, end)) = pending_line.take() {
                    if end != origin {
                        let seg = straight_segment(start, end);
                        emit_segment(out, &mut context, &seg, lattice);
                    }
                }
                close(out, &mut context);
                return Some(context.pen());
            }
            continue;
        }

        if segment.linear(lattice).is_some() {
            if let Some((run_start, run_end)) = pending_line {
                let d1x = i128::from(run_end.x) - i128::from(run_start.x);
                let d1y = i128::from(run_end.y) - i128::from(run_start.y);
                let d2x = i128::from(segment.end.x) - i128::from(run_end.x);
                let d2y = i128::from(segment.end.y) - i128::from(run_end.y);
                let collinear = d1x * d2y == d1y * d2x && d1x * d2x + d1y * d2y >= 0;
                if collinear {
                    pending_line = Some((run_start, segment.end));
                } else {
                    let prev_seg = straight_segment(run_start, run_end);
                    emit_segment(out, &mut context, &prev_seg, lattice);
                    pending_line = Some((segment.start, segment.end));
                }
            } else {
                pending_line = Some((segment.start, segment.end));
            }

            if closing {
                if let Some((start, end)) = pending_line.take() {
                    if end != origin {
                        let seg = straight_segment(start, end);
                        emit_segment(out, &mut context, &seg, lattice);
                    }
                }
                close(out, &mut context);
                return Some(context.pen());
            }
            continue;
        }

        if let Some((start, end)) = pending_line.take() {
            let prev_seg = straight_segment(start, end);
            emit_segment(out, &mut context, &prev_seg, lattice);
        }

        emit_segment(out, &mut context, &segment, lattice);
        if closing {
            close(out, &mut context);
            return Some(context.pen());
        }
    }

    if let Some((start, end)) = pending_line.take() {
        let prev_seg = straight_segment(start, end);
        emit_segment(out, &mut context, &prev_seg, lattice);
    }
    Some(context.pen())
}

fn straight_segment(start: LatticePoint, end: LatticePoint) -> Segment {
    Segment {
        start,
        first: start,
        second: end,
        end,
    }
}

fn emit_segment(
    out: &mut IntToFixedASCII,
    context: &mut GrammarContext,
    segment: &Segment,
    lattice: Lattice,
) {
    let decision = grammar::choose(context, segment, lattice);
    if !decision.elide {
        out.push_command(decision.command.letter(decision.form));
    }
    for value in decision.coords.as_slice() {
        out.push_coord(*value);
    }
    context.advance(decision.command, decision.form, segment, lattice);
}

fn coord_pair_len(x: i64, y: i64, lattice: Lattice) -> usize {
    number_len(x, lattice) + usize::from(y >= 0) + number_len(y, lattice)
}

fn begin_subpath(
    out: &mut IntToFixedASCII,
    context: &mut GrammarContext,
    origin: LatticePoint,
    prev_pen: Option<LatticePoint>,
    allow_rel: bool,
    lattice: Lattice,
) {
    if allow_rel {
        if let Some(pen) = prev_pen {
            let dx = origin.x.saturating_sub(pen.x);
            let dy = origin.y.saturating_sub(pen.y);
            let abs_len = coord_pair_len(origin.x, origin.y, lattice);
            let rel_len = coord_pair_len(dx, dy, lattice);
            if rel_len < abs_len {
                out.push_command(Command::Move.letter(Form::Relative));
                out.push_point(LatticePoint::new(dx, dy));
                context.advance_move(Form::Relative, origin);
                return;
            }
        }
    }
    out.push_command(Command::Move.letter(Form::Absolute));
    out.push_point(origin);
    context.advance_move(Form::Absolute, origin);
}

fn close(out: &mut IntToFixedASCII, context: &mut GrammarContext) {
    out.push_command(Command::Close.letter(Form::Absolute));
    context.close();
    context.seal();
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_types::{BezierSegment, Point2D};

    fn point(value: (f64, f64)) -> Point2D<f64> {
        Point2D {
            x: value.0,
            y: value.1,
        }
    }

    fn cubic(
        start: (f64, f64),
        first: (f64, f64),
        second: (f64, f64),
        end: (f64, f64),
    ) -> BezierSegment {
        BezierSegment {
            p0: point(start),
            p1: point(first),
            p2: point(second),
            p3: point(end),
        }
    }

    fn render(path: &VectorPath) -> String {
        let lattice = Lattice::new(2);
        let mut out = IntToFixedASCII::with_capacity(512, lattice);
        emit_subpath(&mut out, path, lattice);
        String::from_utf8(out.into_bytes()).expect("ascii only")
    }

    #[test]
    fn z_closure_preservation() {
        let square = VectorPath {
            color_id: 0,
            is_closed: true,
            segments: vec![
                cubic((0.0, 0.0), (2.0, 0.0), (6.0, 0.0), (8.0, 0.0)),
                cubic((8.0, 0.0), (8.0, 2.0), (8.0, 6.0), (8.0, 8.0)),
                cubic((8.0, 8.0), (6.0, 8.0), (2.0, 8.0), (0.0, 8.0)),
                cubic((0.0, 8.0), (0.0, 6.0), (0.0, 2.0), (0.0, 0.0)),
            ],
        };
        let data = render(&square);
        assert!(data.ends_with('Z'));
        assert!(!data.contains('C'));

        // A curved closing edge is emitted before the close, never flattened.
        let curved = VectorPath {
            color_id: 0,
            is_closed: true,
            segments: vec![
                cubic((0.0, 0.0), (1.0, -3.0), (3.0, -4.0), (5.0, 0.0)),
                cubic((5.0, 0.0), (7.0, 4.0), (9.0, 3.0), (10.0, 0.0)),
                cubic((10.0, 0.0), (7.0, -6.0), (2.0, -2.0), (0.0, 0.0)),
            ],
        };
        let data = render(&curved);
        assert!(data.ends_with('Z'));
        assert!(data.contains('C') || data.contains('c'));
    }

    #[test]
    fn discontinuous_input_starts_a_new_subpath() {
        let path = VectorPath {
            color_id: 0,
            is_closed: false,
            segments: vec![
                cubic((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)),
                cubic((10.0, 10.0), (11.0, 10.0), (12.0, 10.0), (13.0, 10.0)),
            ],
        };
        let data = render(&path);
        assert_eq!(data.matches('M').count(), 2);
        assert!(!data.contains("10 10-"), "no coordinate may bridge the gap");
    }
}
