//! Exact cubic root solver on `t in (0, 1)` for pixel-cell boundary clipping.

const EPS: f64 = 1.0e-12;

/// Solve `sum_k B_k(t) * c_k = target` for all real roots in `(0, 1)`.
pub(crate) fn cubic_roots_unit(
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    target: f64,
) -> [Option<f64>; 3] {
    let a = -c0 + 3.0 * c1 - 3.0 * c2 + c3;
    let b = 3.0 * (c0 - 2.0 * c1 + c2);
    let c = 3.0 * (c1 - c0);
    let d = c0 - target;
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs()).max(1.0);

    let mut raw = [None; 3];
    let mut count = 0usize;
    if a.abs() <= 1.0e-11 * scale {
        if b.abs() <= 1.0e-11 * scale {
            if c.abs() > 1.0e-12 * scale {
                raw[0] = Some(-d / c);
                count = 1;
            }
        } else {
            let disc = c * c - 4.0 * b * d;
            if disc >= 0.0 {
                let sd = disc.sqrt();
                raw[0] = Some((-c - sd) / (2.0 * b));
                raw[1] = Some((-c + sd) / (2.0 * b));
                count = 2;
            }
        }
    } else {
        let inv_a = 1.0 / a;
        let (b1, c1n, d1) = (b * inv_a, c * inv_a, d * inv_a);
        let p = c1n - b1 * b1 / 3.0;
        let q = (2.0 * b1 * b1 * b1 - 9.0 * b1 * c1n + 27.0 * d1) / 27.0;
        let disc = 0.25 * q * q + (p * p * p) / 27.0;
        let shift = b1 / 3.0;
        if disc > 1.0e-14 {
            let sd = disc.sqrt();
            raw[0] = Some((-0.5 * q + sd).cbrt() + (-0.5 * q - sd).cbrt() - shift);
            count = 1;
        } else if p < -1.0e-14 {
            let r = 2.0 * (-p / 3.0).sqrt();
            let phi = ((1.5 * q / p) * (-3.0 / p).sqrt()).clamp(-1.0, 1.0).acos() / 3.0;
            for (m, slot) in raw.iter_mut().enumerate() {
                *slot =
                    Some(r * (phi - (2.0 * std::f64::consts::PI * m as f64) / 3.0).cos() - shift);
            }
            count = 3;
        } else {
            raw[0] = Some((-q).cbrt() - shift);
            count = 1;
        }
    }

    let mut out = [None; 3];
    let mut out_len = 0usize;
    for r in raw.into_iter().take(count).flatten() {
        if !r.is_finite() || !(-0.02..=1.02).contains(&r) {
            continue;
        }
        let mut t = r.clamp(0.0, 1.0);
        for _ in 0..3 {
            let f = ((a * t + b) * t + c) * t + d;
            let df = (3.0 * a * t + 2.0 * b) * t + c;
            if df.abs() > 1.0e-12 {
                t = (t - f / df).clamp(0.0, 1.0);
            }
        }
        if t > EPS && t < 1.0 - EPS {
            out[out_len] = Some(t);
            out_len += 1;
        }
    }
    out
}
