//! Outer angular trust-region refinement of knot tangent directions.
//!
//! Supports optimizing both interior knots and unpinned open-chain endpoint
//! tangents (`free_start`, `free_end`), while keeping `G1` straight-locked
//! junction tangents fixed.

use crate::banded::Banded;
use crate::energy::{span_local, Model};
use crate::error::FitError;
use crate::metric;
use crate::vec2::{dot, mul, perp, sub};
use kurva_types::Point2D;

const MAX_STEP: f64 = std::f64::consts::FRAC_PI_6 * 0.5;
const TRIALS: usize = 4;

pub fn refine(
    model: &mut Model,
    free_start: bool,
    free_end: bool,
    periodic: bool,
) -> Result<(), FitError> {
    let spans = model.spans();
    if spans == 0 {
        return Ok(());
    }

    let mut knot_var = vec![None; spans + 1];
    let mut unknowns = 0_usize;
    for (k, slot) in knot_var.iter_mut().enumerate() {
        let active = (k > 0 && k < spans) || (k == 0 && free_start) || (k == spans && free_end);
        if active {
            *slot = Some(unknowns);
            unknowns += 1;
        }
    }
    if unknowns == 0 {
        return Ok(());
    }

    let mut matrix = Banded::new(unknowns, 1);
    let mut gradient = vec![0.0; unknowns];
    let chain = model.chain();

    for (index, &sample) in model.samples.iter().enumerate() {
        let (k, t) = span_local(model.assign[index], spans);
        let Some(posed) = chain.evaluate(k, t) else {
            continue;
        };
        let residual = sub(posed.value, sample);
        let u = 1.0 - t;
        let near = mul(perp(model.dirs[k]), 3.0 * model.tau_out(k) * t * u * u);
        let far = mul(
            perp(model.dirs[k + 1]),
            -3.0 * model.tau_in(k + 1) * t * t * u,
        );

        let rows = [
            knot_var[k].map(|row| (row, near)),
            knot_var[k + 1].map(|row| (row, far)),
        ];
        for (p, entry) in rows.iter().enumerate() {
            let Some((row, left)) = *entry else {
                continue;
            };
            gradient[row] += 2.0 * dot(residual, left);
            for entry_right in rows.iter().skip(p) {
                let Some((column, right)) = *entry_right else {
                    continue;
                };
                matrix.add(row, column, 2.0 * dot(left, right));
            }
        }
    }

    matrix.add_ridge(1e-6);
    let step: Vec<f64> = gradient.iter().map(|value| -value).collect();
    let Ok(mut proposal) = matrix.solve(&step) else {
        return Ok(());
    };
    for value in proposal.iter_mut() {
        *value = value.clamp(-MAX_STEP, MAX_STEP);
    }

    let baseline = metric::total(model);
    let saved_dirs = model.dirs.clone();
    let mut scale = 1.0;
    for _ in 0..TRIALS {
        model.dirs.copy_from_slice(&saved_dirs);
        model.turn_dirs(&knot_var, &proposal, scale);
        if periodic {
            model.unify_seam();
        }
        if metric::total(model) <= baseline {
            return Ok(());
        }
        scale *= 0.5;
    }
    model.dirs.copy_from_slice(&saved_dirs);
    Ok(())
}

impl Model {
    /// Rotate active knot directions by `scale * step`, keeping the unit norm.
    fn turn_dirs(&mut self, knot_var: &[Option<usize>], step: &[f64], scale: f64) {
        for (knot, var_opt) in knot_var.iter().enumerate() {
            let Some(var_idx) = *var_opt else {
                continue;
            };
            let angle = step[var_idx] * scale;
            if angle.abs() <= f64::EPSILON {
                continue;
            }
            let current = self.dirs[knot];
            let cosine = angle.cos();
            let sine = angle.sin();
            self.dirs[knot] = Point2D {
                x: current.x * cosine - current.y * sine,
                y: current.x * sine + current.y * cosine,
            };
        }
    }
}
