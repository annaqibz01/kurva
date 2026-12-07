//! Mixed straight-run and curved-arc decomposition for `G1` chains.
//!
//! Isolates genuinely flat runs (e.g. typography stems and rounded-rectangle sides)
//! as exact collinear cubic segments while locking adjacent curved arcs to match
//! their unit chord direction (`G1` tangent continuity).

use crate::error::FitError;
use crate::vec2::{add, dot, mul, norm, sub, unit};
use kurva_types::{BezierSegment, Point2D};

/// Minimum physical length (in pixels) for an interior smooth-bounded sub-run to be straight.
const MIN_STRAIGHT_LEN: f64 = 7.5;
/// Minimum length for a single 2-vertex straight edge inside a chain.
const MIN_SINGLE_EDGE_STRAIGHT_LEN: f64 = 7.5;
/// Shorter minimum length allowed when anchored directly to a G0 cusp endpoint.
const MIN_ANCHORED_STRAIGHT_LEN: f64 = 3.2;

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

fn same_gentle_turn(v0: Point2D<f64>, v1: Point2D<f64>, v2: Point2D<f64>) -> Option<(f64, f64)> {
    let (Some(u0), Some(u1), Some(u2)) = (unit(v0), unit(v1), unit(v2)) else {
        return None;
    };
    let c01 = u0.x * u1.y - u0.y * u1.x;
    let c12 = u1.x * u2.y - u1.y * u2.x;
    let d01 = dot(u0, u1);
    let d12 = dot(u1, u2);
    if d01 < 0.80 || d12 < 0.80 || c01 * c12 <= 0.0 {
        return None;
    }
    let t01 = c01.atan2(d01).abs();
    let t12 = c12.atan2(d12).abs();
    if (0.012..=0.58).contains(&t01) && (0.012..=0.58).contains(&t12) {
        Some((t01, t12))
    } else {
        None
    }
}

fn is_gentle_curved_arc_chord(chain: &[Point2D<f64>], a: usize, b: usize) -> bool {
    let v_run = sub(chain[b], chain[a]);
    let len_run = norm(v_run);
    if a > 0 && b + 1 < chain.len() {
        let v_prev = sub(chain[a], chain[a - 1]);
        let v_next = sub(chain[b + 1], chain[b]);
        if same_gentle_turn(v_prev, v_run, v_next).is_none() {
            return false;
        }
        if b - a == 1 {
            return len_run <= 3.6 * norm(v_prev).min(norm(v_next));
        }
        return max_chord_deviation(&chain[a..=b]) > 0.012;
    }
    if a == 0 && b + 2 < chain.len() && b - a == 1 {
        let v_next1 = sub(chain[b + 1], chain[b]);
        let v_next2 = sub(chain[b + 2], chain[b + 1]);
        if let Some((t01, t12)) = same_gentle_turn(v_run, v_next1, v_next2) {
            return len_run <= 2.5 * norm(v_next1) && t01 <= 1.8 * t12;
        }
    }
    if b + 1 == chain.len() && a >= 2 && b - a == 1 {
        let v_prev2 = sub(chain[a - 1], chain[a - 2]);
        let v_prev1 = sub(chain[a], chain[a - 1]);
        if let Some((t01, t12)) = same_gentle_turn(v_prev2, v_prev1, v_run) {
            return len_run <= 2.5 * norm(v_prev1) && t12 <= 1.8 * t01;
        }
    }
    false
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
    fit_mixed_chain_with_inflections(chain, &[], eps)
}

/// Fits a canonical open chain while preserving `InflectionAnchor` indices as `G1` split knots.
pub(crate) fn fit_mixed_chain_with_inflections(
    chain: &[Point2D<f64>],
    inflections: &[usize],
    eps: f64,
) -> Result<Vec<BezierSegment>, FitError> {
    let n = chain.len();
    if n == 2 || max_chord_deviation(chain) <= eps * 0.5 {
        return Ok(vec![collinear_cubic(chain[0], chain[n - 1])]);
    }
    if inflections.is_empty() {
        if let Some(arc_segments) = crate::circle::fit_circular_arc(chain, eps) {
            return Ok(arc_segments);
        }
    }

    let runs = find_straight_runs(chain, eps);
    if runs.is_empty() {
        return Ok(fit_curve_span_with_inflections(
            chain,
            0,
            n - 1,
            None,
            None,
            inflections,
            eps,
        ));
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
            Part::Straight(a, b) => {
                let mut prev = a;
                for &k in inflections {
                    if k > prev && k < b {
                        segments.push(collinear_cubic(chain[prev], chain[k]));
                        prev = k;
                    }
                }
                segments.push(collinear_cubic(chain[prev], chain[b]));
            }
            Part::Curve(a, b, start_tan, end_tan) => {
                if b > a {
                    segments.extend(fit_curve_span_with_inflections(
                        chain,
                        a,
                        b,
                        start_tan,
                        end_tan,
                        inflections,
                        eps,
                    ));
                }
            }
        }
    }
    Ok(segments)
}

fn fit_curve_span_with_inflections(
    chain: &[Point2D<f64>],
    a: usize,
    b: usize,
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
    inflections: &[usize],
    eps: f64,
) -> Vec<BezierSegment> {
    let mut knots = vec![a];
    for &k in inflections {
        if k > a && k < b && knots.last().is_some_and(|&prev| k > prev) {
            knots.push(k);
        }
    }
    knots.push(b);

    let mut segs = Vec::new();
    for (idx, w) in knots.windows(2).enumerate() {
        let (sa, sb) = (w[0], w[1]);
        let st = if idx == 0 {
            start_tan
        } else {
            Some(crate::area_moment_subdiv::estimate_vertex_tangent(
                chain, sa,
            ))
        };
        let et = if idx + 2 == knots.len() {
            end_tan
        } else {
            Some(crate::area_moment_subdiv::estimate_vertex_tangent(
                chain, sb,
            ))
        };
        segs.extend(crate::area_moment_subdiv::fit_span_area_moment(
            &chain[sa..=sb],
            st,
            et,
            eps,
        ));
    }
    segs
}
