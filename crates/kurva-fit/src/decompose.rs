//! Mixed straight-run and curved-arc decomposition for `G1` chains.
//!
//! Isolates genuinely flat runs (e.g. typography stems and rounded-rectangle sides)
//! as exact collinear cubic segments while locking adjacent curved arcs to match
//! their unit chord direction (`G1` tangent continuity).

use crate::error::FitError;
use crate::refine;
use crate::vec2::{add, dot, mul, norm, sub, unit};
use kurva_types::{BezierSegment, Point2D};

/// Minimum physical length (in pixels) for an interior smooth-bounded sub-run to be straight.
const MIN_STRAIGHT_LEN: f64 = 7.5;
/// Minimum length for a single 2-vertex straight edge inside a chain.
const MIN_SINGLE_EDGE_STRAIGHT_LEN: f64 = 7.5;
/// Shorter minimum length allowed when anchored directly to a G0 cusp endpoint.
const MIN_ANCHORED_STRAIGHT_LEN: f64 = 4.0;

#[derive(Clone, Copy)]
enum Part {
    Straight(usize, usize),
    Curve(usize, usize, Option<Point2D<f64>>, Option<Point2D<f64>>),
}

pub(crate) fn max_chord_deviation(chain: &[Point2D<f64>]) -> f64 {
    if chain.len() < 3 {
        return 0.0;
    }
    let p0 = chain[0];
    let pm = chain[chain.len() - 1];
    let chord = sub(pm, p0);
    let len_sq = dot(chord, chord);
    let mut max_dev = 0.0_f64;
    for &p in &chain[1..chain.len() - 1] {
        let dev = if len_sq <= 1.0e-18 {
            norm(sub(p, p0))
        } else {
            let t = (dot(sub(p, p0), chord) / len_sq).clamp(0.0, 1.0);
            let proj = add(p0, mul(chord, t));
            norm(sub(p, proj))
        };
        if dev > max_dev {
            max_dev = dev;
        }
    }
    max_dev
}

pub(crate) fn collinear_cubic(p0: Point2D<f64>, pm: Point2D<f64>) -> BezierSegment {
    let chord = sub(pm, p0);
    BezierSegment {
        p0,
        p1: add(p0, mul(chord, 1.0 / 3.0)),
        p2: add(p0, mul(chord, 2.0 / 3.0)),
        p3: pm,
    }
}

fn is_gentle_curved_arc_chord(chain: &[Point2D<f64>], a: usize, b: usize) -> bool {
    if a == 0 || b + 1 >= chain.len() {
        return false;
    }
    let v_prev = sub(chain[a], chain[a - 1]);
    let v_run = sub(chain[b], chain[a]);
    let v_next = sub(chain[b + 1], chain[b]);
    let len_prev = norm(v_prev);
    let len_run = norm(v_run);
    let len_next = norm(v_next);
    let (Some(prev), Some(run), Some(next)) = (unit(v_prev), unit(v_run), unit(v_next)) else {
        return false;
    };
    let cross_in = prev.x * run.y - prev.y * run.x;
    let cross_out = run.x * next.y - run.y * next.x;
    let dot_in = dot(prev, run);
    let dot_out = dot(run, next);
    if dot_in < 0.80 || dot_out < 0.80 || cross_in * cross_out <= 0.0 {
        return false;
    }
    let turn_in = cross_in.atan2(dot_in).abs();
    let turn_out = cross_out.atan2(dot_out).abs();
    if !(0.025..=0.58).contains(&turn_in) || !(0.025..=0.58).contains(&turn_out) {
        return false;
    }
    if b - a == 1 {
        return len_run <= 2.8 * len_prev.min(len_next);
    }
    max_chord_deviation(&chain[a..=b]) > 0.015
}

/// Finds non-overlapping maximal straight runs `(start, end)` inside `chain`.
pub(crate) fn find_straight_runs(chain: &[Point2D<f64>], eps: f64) -> Vec<(usize, usize)> {
    let n = chain.len();
    if n < 2 {
        return Vec::new();
    }
    let tol = (eps * 0.16).min(0.14);
    let mut runs = Vec::new();
    let mut a = 0_usize;

    while a + 1 < n {
        let mut best_b = None;
        let edge_len = norm(sub(chain[a + 1], chain[a]));
        if edge_len >= MIN_SINGLE_EDGE_STRAIGHT_LEN && !is_gentle_curved_arc_chord(chain, a, a + 1)
        {
            best_b = Some(a + 1);
        }
        for b in (a + 2)..n {
            if max_chord_deviation(&chain[a..=b]) <= tol {
                let min_len = if a == 0 || b + 1 == n {
                    MIN_ANCHORED_STRAIGHT_LEN
                } else {
                    MIN_STRAIGHT_LEN
                };
                if norm(sub(chain[b], chain[a])) >= min_len
                    && !is_gentle_curved_arc_chord(chain, a, b)
                {
                    best_b = Some(b);
                }
            } else {
                break;
            }
        }
        if let Some(b) = best_b {
            runs.push((a, b));
            a = b;
        } else {
            a += 1;
        }
    }
    runs
}

/// Fits a canonical open chain by separating straight runs from curved spans with `G1` locks.
pub(crate) fn fit_mixed_chain(
    chain: &[Point2D<f64>],
    eps: f64,
) -> Result<Vec<BezierSegment>, FitError> {
    let n = chain.len();
    if n == 2 || max_chord_deviation(chain) <= eps * 0.5 {
        return Ok(vec![collinear_cubic(chain[0], chain[n - 1])]);
    }
    if let Some(arc_segments) = crate::circle::fit_circular_arc(chain, eps) {
        return Ok(arc_segments);
    }

    let runs = find_straight_runs(chain, eps);
    if runs.is_empty() {
        return refine::fit_arc(chain, eps, false);
    }

    let mut parts: Vec<Part> = Vec::new();
    let mut cursor = 0_usize;
    for (idx, &(ra, rb)) in runs.iter().enumerate() {
        if ra > cursor {
            let prev_tan = if idx > 0 {
                let (pa, pb) = runs[idx - 1];
                unit(sub(chain[pb], chain[pa]))
            } else {
                None
            };
            let next_tan = unit(sub(chain[rb], chain[ra]));
            parts.push(Part::Curve(cursor, ra, prev_tan, next_tan));
        }
        parts.push(Part::Straight(ra, rb));
        cursor = rb;
    }
    if cursor + 1 < n {
        let prev_tan = runs
            .last()
            .and_then(|&(pa, pb)| unit(sub(chain[pb], chain[pa])));
        parts.push(Part::Curve(cursor, n - 1, prev_tan, None));
    }

    let mut segments = Vec::new();
    for part in parts {
        match part {
            Part::Straight(a, b) => segments.push(collinear_cubic(chain[a], chain[b])),
            Part::Curve(a, b, start_tan, end_tan) => {
                if b > a {
                    segments.extend(refine::fit_arc_with_tangents(
                        &chain[a..=b],
                        eps,
                        false,
                        start_tan,
                        end_tan,
                    )?);
                }
            }
        }
    }
    Ok(segments)
}
