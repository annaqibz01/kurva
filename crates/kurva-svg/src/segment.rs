//! Segment geometry evaluated on the integer lattice.

use crate::lattice::{Lattice, LatticePoint};

/// Axis a collapsed cubic runs along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Axis {
    Any,
    Horizontal,
    Vertical,
}

/// A cubic segment whose end points live on the integer lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Segment {
    pub(crate) start: LatticePoint,
    pub(crate) first: LatticePoint,
    pub(crate) second: LatticePoint,
    pub(crate) end: LatticePoint,
}

impl Segment {
    /// True when start and end coincide and both handles stay within `0.02 px`.
    pub(crate) fn is_zero_degenerate(&self, lattice: Lattice) -> bool {
        self.end == self.start
            && point_within_tol(self.start, self.first, lattice)
            && point_within_tol(self.start, self.second, lattice)
    }

    /// Returns the axis when the cubic traces its chord within `0.02 px` without overshoot.
    pub(crate) fn linear(&self, lattice: Lattice) -> Option<Axis> {
        if self.end == self.start
            || !on_chord(self.start, self.end, self.first, lattice)
            || !on_chord(self.start, self.end, self.second, lattice)
        {
            return None;
        }
        if self.end.y == self.start.y {
            Some(Axis::Horizontal)
        } else if self.end.x == self.start.x {
            Some(Axis::Vertical)
        } else {
            Some(Axis::Any)
        }
    }

    /// Control point of the quadratic approximating this cubic within `0.02 px`.
    pub(crate) fn quadratic_control(&self, lattice: Lattice) -> Option<LatticePoint> {
        let q1x = 3 * i128::from(self.first.x) - i128::from(self.start.x);
        let q1y = 3 * i128::from(self.first.y) - i128::from(self.start.y);
        let q2x = 3 * i128::from(self.second.x) - i128::from(self.end.x);
        let q2y = 3 * i128::from(self.second.y) - i128::from(self.end.y);

        let sx = q1x + q2x;
        let sy = q1y + q2y;
        let qx = round_div4_half_to_even(sx);
        let qy = round_div4_half_to_even(sy);
        let rx = sx - 4 * i128::from(qx);
        let ry = sy - 4 * i128::from(qy);
        let dx = q1x - q2x;
        let dy = q1y - q2y;

        if !within_quadratic_tol(dx, dy, rx, ry, lattice) {
            return None;
        }
        Some(LatticePoint::new(qx, qy))
    }
}

fn round_div4_half_to_even(value: i128) -> i64 {
    let q = value.div_euclid(4);
    let r = value.rem_euclid(4);
    let rounded = match r {
        0 | 1 => q,
        3 => q + 1,
        2 => {
            if q & 1 != 0 {
                q + 1
            } else {
                q
            }
        }
        _ => q,
    };
    rounded.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

fn point_within_tol(origin: LatticePoint, point: LatticePoint, lattice: Lattice) -> bool {
    let dx = i128::from(point.x) - i128::from(origin.x);
    let dy = i128::from(point.y) - i128::from(origin.y);
    let div = lattice.divisor();
    if let Some(ok) = point_within_tol_checked(dx, dy, div) {
        return ok;
    }
    let dx_f = dx as f64;
    let dy_f = dy as f64;
    let div_f = div as f64;
    2500.0 * (dx_f * dx_f + dy_f * dy_f) <= div_f * div_f
}

fn point_within_tol_checked(dx: i128, dy: i128, div: i64) -> Option<bool> {
    let dist_sq = dx.checked_mul(dx)?.checked_add(dy.checked_mul(dy)?)?;
    if div % 50 == 0 {
        let tau = i128::from(div / 50);
        return Some(dist_sq <= tau * tau);
    }
    let div_sq = i128::from(div).checked_mul(i128::from(div))?;
    Some(2500_i128.checked_mul(dist_sq)? <= div_sq)
}

fn on_chord(start: LatticePoint, end: LatticePoint, point: LatticePoint, lattice: Lattice) -> bool {
    let dx = i128::from(end.x) - i128::from(start.x);
    let dy = i128::from(end.y) - i128::from(start.y);
    let ax = i128::from(point.x) - i128::from(start.x);
    let ay = i128::from(point.y) - i128::from(start.y);
    let div = lattice.divisor();
    if let Some(ok) = on_chord_checked(dx, dy, ax, ay, div) {
        return ok;
    }
    let (dx_f, dy_f, ax_f, ay_f) = (dx as f64, dy as f64, ax as f64, ay as f64);
    let dot_chord = dx_f * dx_f + dy_f * dy_f;
    let dot_arm = dx_f * ax_f + dy_f * ay_f;
    if dot_arm < 0.0 || dot_arm > dot_chord {
        return false;
    }
    let cross = dx_f * ay_f - dy_f * ax_f;
    let div_f = div as f64;
    2500.0 * cross * cross <= div_f * div_f * dot_chord
}

fn on_chord_checked(dx: i128, dy: i128, ax: i128, ay: i128, div: i64) -> Option<bool> {
    let dot_chord = dx.checked_mul(dx)?.checked_add(dy.checked_mul(dy)?)?;
    let dot_arm = dx.checked_mul(ax)?.checked_add(dy.checked_mul(ay)?)?;
    if dot_arm < 0 || dot_arm > dot_chord {
        return Some(false);
    }
    let cross = dx.checked_mul(ay)?.checked_sub(dy.checked_mul(ax)?)?;
    let cross_sq = cross.checked_mul(cross)?;
    if div % 50 == 0 {
        let tau = i128::from(div / 50);
        let rhs = (tau * tau).checked_mul(dot_chord)?;
        return Some(cross_sq <= rhs);
    }
    let lhs = 2500_i128.checked_mul(cross_sq)?;
    let div_sq = i128::from(div).checked_mul(i128::from(div))?;
    Some(lhs <= div_sq.checked_mul(dot_chord)?)
}

fn within_quadratic_tol(dx: i128, dy: i128, rx: i128, ry: i128, lattice: Lattice) -> bool {
    let div = lattice.divisor();
    if div % 50 == 0 {
        if let Some(ok) = quadratic_tol_checked(dx, dy, rx, ry, i128::from(div / 50)) {
            return ok;
        }
    }
    let d_norm = (dx as f64).hypot(dy as f64);
    let r_norm = (rx as f64).hypot(ry as f64);
    let t_bound = 72.0 * (div as f64) / 50.0;
    2.0 * 3.0_f64.sqrt() * d_norm + 9.0 * r_norm <= t_bound
}

fn quadratic_tol_checked(dx: i128, dy: i128, rx: i128, ry: i128, tau: i128) -> Option<bool> {
    let t_val = 72_i128.checked_mul(tau)?;
    let t_sq = t_val.checked_mul(t_val)?;
    let d_sq = dx.checked_mul(dx)?.checked_add(dy.checked_mul(dy)?)?;
    let r_sq = rx.checked_mul(rx)?.checked_add(ry.checked_mul(ry)?)?;
    let a2 = 12_i128.checked_mul(d_sq)?;
    let b2 = 81_i128.checked_mul(r_sq)?;
    let k = t_sq.checked_add(b2)?.checked_sub(a2)?;
    if k < 0 {
        return Some(false);
    }
    let lhs = 4_i128.checked_mul(t_sq)?.checked_mul(b2)?;
    let rhs = k.checked_mul(k)?;
    Some(lhs <= rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: i64, y: i64) -> LatticePoint {
        LatticePoint::new(x, y)
    }

    #[test]
    fn linear_accepts_calibrated_perpendicular_deviation_and_rejects_above() {
        let s2 = Lattice::new(2);
        let ok = Segment {
            start: pt(0, 0),
            first: pt(100, 2),
            second: pt(200, -2),
            end: pt(300, 0),
        };
        assert_eq!(ok.linear(s2), Some(Axis::Horizontal));

        let too_far = Segment {
            start: pt(0, 0),
            first: pt(100, 3),
            second: pt(200, 0),
            end: pt(300, 0),
        };
        assert_eq!(too_far.linear(s2), None);
    }

    #[test]
    fn linear_rejects_collinear_foldback_and_overshoot() {
        let s2 = Lattice::new(2);
        let overshoot = Segment {
            start: pt(0, 0),
            first: pt(-10, 0),
            second: pt(110, 0),
            end: pt(100, 0),
        };
        assert_eq!(overshoot.linear(s2), None);
    }

    #[test]
    fn zero_degenerate_drops_tiny_loops_but_keeps_teardrops() {
        let s2 = Lattice::new(2);
        let tiny = Segment {
            start: pt(100, 100),
            first: pt(102, 100),
            second: pt(100, 98),
            end: pt(100, 100),
        };
        assert!(tiny.is_zero_degenerate(s2));

        let teardrop = Segment {
            start: pt(100, 100),
            first: pt(103, 100),
            second: pt(100, 100),
            end: pt(100, 100),
        };
        assert!(!teardrop.is_zero_degenerate(s2));
    }

    #[test]
    fn round_div4_rounds_half_ties_to_even() {
        assert_eq!(round_div4_half_to_even(2), 0);
        assert_eq!(round_div4_half_to_even(-2), 0);
        assert_eq!(round_div4_half_to_even(6), 2);
        assert_eq!(round_div4_half_to_even(-6), -2);
    }
}
