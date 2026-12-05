//! Mixed straight-run and curved-arc decomposition for `G1` chains.
//!
//! Isolates genuinely flat runs (e.g. typography stems and rounded-rectangle sides)
//! as exact collinear cubic segments while locking adjacent curved arcs to match
//! their unit chord direction (`G1` tangent continuity).

use crate::error::FitError;
use crate::refine;
use crate::vec2::{add, dot, mul, norm, sub, unit};
use kurva_types::{BezierSegment, Point2D};

/// Minimum physical length (in pixels) for a multi-vertex sub-run to be treated as straight.
const MIN_STRAIGHT_LEN: f64 = 4.0;
/// Minimum length (in pixels) for a single collapsed 2-vertex edge to be treated as straight.
const MIN_SINGLE_EDGE_STRAIGHT_LEN: f64 = 5.5;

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

/// Finds non-overlapping maximal straight runs `(start, end)` inside `chain`.
pub(crate) fn find_straight_runs(chain: &[Point2D<f64>], eps: f64) -> Vec<(usize, usize)> {
    let n = chain.len();
    if n < 2 {
        return Vec::new();
    }
    let tol = (eps * 0.28).min(0.25);
    let mut runs = Vec::new();
    let mut a = 0_usize;

    while a + 1 < n {
        let mut best_b = None;
        if norm(sub(chain[a + 1], chain[a])) >= MIN_SINGLE_EDGE_STRAIGHT_LEN {
            best_b = Some(a + 1);
        }
        for b in (a + 2)..n {
            if max_chord_deviation(&chain[a..=b]) <= tol {
                if norm(sub(chain[b], chain[a])) >= MIN_STRAIGHT_LEN {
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
