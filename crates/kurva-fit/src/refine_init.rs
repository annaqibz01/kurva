//! Hermite-model initialization and smoothed endpoint tangent estimation.

use crate::energy::{self, Model};
use crate::error::FitError;
use crate::parameter::centripetal;
use crate::vec2::{add, mul, norm, sub, unit};
use kurva_types::Point2D;

const GAMMA: f64 = 0.30;

pub(crate) fn initial_model(
    samples: &[Point2D<f64>],
    knots: &[usize],
    start_tan: Option<Point2D<f64>>,
    end_tan: Option<Point2D<f64>>,
) -> Result<Model, FitError> {
    let count = knots.len();
    if count < 2 {
        return Err(FitError::Internal(String::from(
            "a fitted arc needs at least two knots",
        )));
    }
    let base: Vec<Point2D<f64>> = knots.iter().map(|&index| samples[index]).collect();
    let params = centripetal(samples);
    let mut assign = vec![0.0; samples.len()];
    for (span, pair) in knots.windows(2).enumerate() {
        let (start, end) = (pair[0], pair[1]);
        let span_param = (params[end] - params[start]).max(1e-12);
        for index in start..=end {
            let fraction = ((params[index] - params[start]) / span_param).clamp(0.0, 1.0);
            assign[index] = span as f64 + fraction;
        }
    }
    let mut drift = Vec::with_capacity(count);
    for k in 0..count {
        let fallback = Point2D { x: 1.0, y: 0.0 };
        let direction = if k == 0 {
            start_tan
                .and_then(unit)
                .or_else(|| smooth_tangent_at(samples, 0, true))
                .or_else(|| unit(sub(samples[knots[1]], samples[0])))
        } else if k + 1 == count {
            end_tan
                .and_then(unit)
                .or_else(|| smooth_tangent_at(samples, samples.len() - 1, false))
                .or_else(|| unit(sub(samples[samples.len() - 1], samples[knots[count - 2]])))
        } else {
            unit(sub(samples[knots[k + 1]], samples[knots[k - 1]]))
        };
        drift.push(direction.unwrap_or(fallback));
    }
    let mut y = vec![0.0; 3 * count];
    let mut lo = vec![0.0; 3 * count];
    let mut hi = vec![0.0; 3 * count];
    for k in 0..count {
        let chord_out = if k + 1 < count {
            norm(sub(base[k + 1], base[k]))
        } else {
            0.0
        };
        let chord_in = if k > 0 {
            norm(sub(base[k], base[k - 1]))
        } else {
            0.0
        };
        let tin = energy::tau_in_var(k);
        if k > 0 && chord_in.is_finite() {
            let l = (0.05 * chord_in).max(1e-6);
            let h = (0.75 * chord_in).max(l);
            y[tin] = (chord_in / 3.0).clamp(l, h);
            lo[tin] = l;
            hi[tin] = h;
        }
        let tout = energy::tau_out_var(k);
        if k + 1 < count && chord_out.is_finite() {
            let l = (0.05 * chord_out).max(1e-6);
            let h = (0.75 * chord_out).max(l);
            y[tout] = (chord_out / 3.0).clamp(l, h);
            lo[tout] = l;
            hi[tout] = h;
        }
        let shift = energy::drift_var(k);
        if k == 0 || k + 1 == count {
            lo[shift] = 0.0;
            hi[shift] = 0.0;
        } else {
            let feature = chord_in.min(chord_out).max(1e-9);
            let bound = GAMMA * feature;
            lo[shift] = -bound;
            hi[shift] = bound;
        }
    }
    let dirs = drift.clone();
    Ok(Model {
        base,
        drift,
        dirs,
        y,
        lo,
        hi,
        samples: samples.to_vec(),
        assign,
    })
}

/// Smoothed local tangent over up to 5 nearby samples within 3.5 px reach, falling back
/// to second-order finite differences on sparse 3-point inputs.
fn smooth_tangent_at(
    samples: &[Point2D<f64>],
    index: usize,
    forward: bool,
) -> Option<Point2D<f64>> {
    if samples.len() < 3 || index >= samples.len() {
        return None;
    }
    if samples.len() >= 5 {
        let origin = samples[index];
        let mut acc = Point2D { x: 0.0, y: 0.0 };
        for step in 1..5.min(samples.len()) {
            let pt = if forward {
                samples.get(index + step)?
            } else {
                samples.get(index.checked_sub(step)?)?
            };
            let delta = if forward {
                sub(*pt, origin)
            } else {
                sub(origin, *pt)
            };
            let d = norm(delta);
            if d > 3.5 && step > 1 {
                break;
            }
            let w = 1.0 / (step as f64);
            acc = add(acc, mul(delta, w));
        }
        if norm(acc) > 1e-12 {
            return unit(acc);
        }
    }
    let vector = if forward {
        let ahead = samples.get(index + 2)?;
        sub(
            mul(samples[index + 1], 4.0),
            add(mul(samples[index], 3.0), *ahead),
        )
    } else {
        if index < 2 {
            return None;
        }
        let near = mul(samples[index - 1], 4.0);
        sub(mul(samples[index], 3.0), sub(near, samples[index - 2]))
    };
    unit(vector)
}
