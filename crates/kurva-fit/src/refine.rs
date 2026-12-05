//! Sub-arc refinement: bi-level optimisation plus curvature-weighted span splitting.

use crate::angular;
use crate::curve::reverse_segment;
use crate::error::FitError;
use crate::measure::{evaluate, split_index, Fitted};
use crate::metric;
use crate::parameter::project_sweep;
use crate::pdas;
use crate::refine_init::initial_model;
use crate::vec2::mul;
use kurva_types::{BezierSegment, Point2D};

const ITERATIONS: usize = 32;
const MAX_SPANS: usize = 64;

/// Fit one sub-arc without fixed endpoint tangent locks.
pub fn fit_arc(
    points: &[Point2D<f64>],
    eps: f64,
    periodic: bool,
) -> Result<Vec<BezierSegment>, FitError> {
    fit_arc_with_tangents(points, eps, periodic, None, None)
}

/// Fit one sub-arc, optionally locking start/end unit tangents to adjacent straight runs.
pub fn fit_arc_with_tangents(
    points: &[Point2D<f64>],
    eps: f64,
    periodic: bool,
    fixed_start: Option<Point2D<f64>>,
    fixed_end: Option<Point2D<f64>>,
) -> Result<Vec<BezierSegment>, FitError> {
    let mut samples = dedupe(points);
    if samples.len() < 2 {
        return Ok(Vec::new());
    }
    let flip = lexicographic(&samples[samples.len() - 1], &samples[0]);
    let (start_tan, end_tan) = if flip {
        samples.reverse();
        (
            fixed_end.map(|t| mul(t, -1.0)),
            fixed_start.map(|t| mul(t, -1.0)),
        )
    } else {
        (fixed_start, fixed_end)
    };

    let mut knots = if periodic && samples.len() >= 9 {
        let last = samples.len() - 1;
        vec![0, last / 4, last / 2, 3 * last / 4, last]
    } else {
        vec![0, samples.len() - 1]
    };

    let free_start = periodic || start_tan.is_none();
    let free_end = periodic || end_tan.is_none();
    let mut best: Option<Fitted> = None;
    for _ in 0..MAX_SPANS {
        let fitted = fit_spans(
            &samples,
            &knots,
            periodic,
            start_tan,
            end_tan,
            (free_start, free_end),
        )?;
        let reached = fitted.error <= eps;
        let candidate = split_index(&samples, &fitted.chain, &knots);
        if best.as_ref().is_none_or(|held| fitted.error < held.error) {
            best = Some(fitted);
        }
        if reached {
            break;
        }
        let Some(index) = candidate else {
            break;
        };
        knots.push(index);
        knots.sort_unstable();
    }
    let Some(fitted) = best else {
        return Err(FitError::Internal(String::from(
            "no span configuration was fitted",
        )));
    };
    let mut segments = fitted.chain.segments();
    if flip {
        segments.reverse();
        segments = segments.into_iter().map(reverse_segment).collect();
    }
    Ok(segments)
}

fn fit_spans(
    samples: &[Point2D<f64>],
    knots: &[usize],
    periodic: bool,
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
    free_ends: (bool, bool),
) -> Result<Fitted, FitError> {
    let mut model = initial_model(samples, knots, start_tan, end_tan)?;
    if periodic {
        model.unify_seam();
    }
    let mut best_energy = metric::total(&model);
    let mut best_model = model.clone();
    let mut previous = best_energy;
    for _ in 0..ITERATIONS {
        model.assign = project_sweep(&model.chain(), samples, &model.assign);
        let y = pdas::solve(&model)?;
        model.set_y(y);
        angular::refine(&mut model, free_ends.0, free_ends.1, periodic)?;
        if periodic {
            model.unify_seam();
        }
        let energy = metric::total(&model);
        if energy < best_energy {
            best_energy = energy;
            best_model = model.clone();
        }
        if (previous - energy).abs() <= 1e-12 * energy.abs().max(1.0) {
            break;
        }
        previous = energy;
    }
    Ok(evaluate(&best_model, knots))
}

fn dedupe(points: &[Point2D<f64>]) -> Vec<Point2D<f64>> {
    let mut unique: Vec<Point2D<f64>> = Vec::with_capacity(points.len());
    for &point in points {
        let duplicate = unique.last().is_some_and(|held| {
            (held.x - point.x).abs() <= 1e-12 && (held.y - point.y).abs() <= 1e-12
        });
        if !duplicate {
            unique.push(point);
        }
    }
    unique
}

fn lexicographic(left: &Point2D<f64>, right: &Point2D<f64>) -> bool {
    if (left.x - right.x).abs() > 1e-12 {
        return left.x < right.x;
    }
    left.y < right.y
}
