//! Bounded-variable primal-dual active set solver for the inner quadratic program.
//!
//! `min 1/2 d^T H d - b^T d` subject to `lo <= d <= hi`, where the free block is
//! factorised with the banded Cholesky solver and the active block is pinned at its
//! bound. The active set is updated by Lagrange multiplier signs and terminates once
//! it stops changing (typically within five sweeps).

use crate::banded::Banded;
use crate::energy::{self, Model, BANDWIDTH};
use crate::error::FitError;

const MAX_SWEEPS: usize = 12;
const MULTIPLIER_TOLERANCE: f64 = 1e-10;

/// Solve the inner program and return the absolute variable vector.
pub fn solve(model: &Model) -> Result<Vec<f64>, FitError> {
    let count = model.vars();
    let (matrix, rhs) = energy::assemble(model);
    let lo: Vec<f64> = (0..count).map(|i| model.lo[i] - model.y[i]).collect();
    let hi: Vec<f64> = (0..count).map(|i| model.hi[i] - model.y[i]).collect();

    let mut delta = vec![0.0; count];
    let mut fixed = vec![false; count];
    let mut side = vec![0_i8; count];
    for i in 0..count {
        if (hi[i] - lo[i]).abs() <= f64::EPSILON {
            fixed[i] = true;
            side[i] = -1;
            delta[i] = lo[i];
        }
    }

    let mut free = Vec::with_capacity(count);
    let mut map = vec![usize::MAX; count];
    let mut reduced = Banded::new(count, BANDWIDTH);
    let mut block = Vec::with_capacity(count);
    let mut step = Vec::with_capacity(count);
    let mut gradient = Vec::with_capacity(count);

    let mut sweep = 0;
    while sweep < MAX_SWEEPS {
        sweep += 1;
        free.clear();
        for (i, &is_fixed) in fixed.iter().enumerate() {
            if !is_fixed {
                free.push(i);
            }
        }
        if free.is_empty() {
            break;
        }
        reduce_into(
            &matrix,
            &rhs,
            &free,
            &delta,
            &fixed,
            &mut map,
            &mut reduced,
            &mut block,
        );
        step.resize(free.len(), 0.0);
        reduced.solve_into(&block, &mut step)?;
        for (slot, &index) in free.iter().enumerate() {
            delta[index] = step[slot];
        }
        let mut clamped = false;
        for &index in &free {
            if delta[index] < lo[index] {
                delta[index] = lo[index];
                fixed[index] = true;
                side[index] = -1;
                clamped = true;
            } else if delta[index] > hi[index] {
                delta[index] = hi[index];
                fixed[index] = true;
                side[index] = 1;
                clamped = true;
            }
        }
        if clamped {
            continue;
        }
        matrix.multiply_into(&delta, &mut gradient);
        let mut released = false;
        for i in 0..count {
            if !fixed[i] || (hi[i] - lo[i]).abs() <= f64::EPSILON {
                continue;
            }
            let slope = gradient[i] - rhs[i];
            if (side[i] < 0 && slope < -MULTIPLIER_TOLERANCE)
                || (side[i] > 0 && slope > MULTIPLIER_TOLERANCE)
            {
                fixed[i] = false;
                released = true;
            }
        }
        if !released {
            return Ok(absolute(model, &delta));
        }
    }
    Ok(absolute(model, &delta))
}

fn absolute(model: &Model, delta: &[f64]) -> Vec<f64> {
    (0..delta.len())
        .map(|i| (model.y[i] + delta[i]).clamp(model.lo[i], model.hi[i]))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn reduce_into(
    matrix: &Banded,
    rhs: &[f64],
    free: &[usize],
    delta: &[f64],
    fixed: &[bool],
    map: &mut [usize],
    reduced: &mut Banded,
    block: &mut Vec<f64>,
) {
    map.fill(usize::MAX);
    for (slot, &index) in free.iter().enumerate() {
        map[index] = slot;
    }
    reduced.reset(free.len(), BANDWIDTH);
    block.clear();
    for (slot, &index) in free.iter().enumerate() {
        let mut acc = rhs[index];
        let start = index.saturating_sub(BANDWIDTH);
        let stop = (index + BANDWIDTH + 1).min(matrix.order());
        for column in start..stop {
            let value = matrix.get(index, column);
            if fixed[column] {
                acc -= value * delta[column];
            } else if column <= index {
                reduced.add(slot, map[column], value);
            }
        }
        block.push(acc);
    }
    reduced.add_ridge(1e-12);
}
