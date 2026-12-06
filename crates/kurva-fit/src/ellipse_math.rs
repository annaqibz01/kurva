//! Linear-algebra and conic-to-geometric helpers for Halir-Flusser ellipse fitting.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub(crate) type Mat3 = [[f64; 3]; 3];

pub(crate) fn invert_3x3(m: Mat3) -> Option<Mat3> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            c00 * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            c01 * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            c02 * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

pub(crate) fn transpose_3x3(m: Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub(crate) fn mul_3x3(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

pub(crate) fn neg_mul_3x3(a: Mat3, b: Mat3) -> Mat3 {
    let m = mul_3x3(a, b);
    std::array::from_fn(|i| std::array::from_fn(|j| -m[i][j]))
}

pub(crate) fn add_3x3(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

pub(crate) fn mul_mat_vec(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(crate) fn solve_ellipse_eigenvector(m: Mat3) -> Option<[f64; 3]> {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let p2 = -tr;
    let p1 = (m[0][0] * m[1][1] - m[0][1] * m[1][0])
        + (m[0][0] * m[2][2] - m[0][2] * m[2][0])
        + (m[1][1] * m[2][2] - m[1][2] * m[2][1]);
    let p0 = -(m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]));
    for lambda in cubic_real_roots(p2, p1, p0) {
        if let Some(vec) = nullspace_3x3(m, lambda) {
            if 4.0 * vec[0] * vec[2] - vec[1] * vec[1] > 1e-12 {
                return Some(vec);
            }
        }
    }
    None
}

fn cubic_real_roots(p2: f64, p1: f64, p0: f64) -> Vec<f64> {
    let q = (3.0 * p1 - p2 * p2) / 9.0;
    let r = (9.0 * p2 * p1 - 27.0 * p0 - 2.0 * p2 * p2 * p2) / 54.0;
    let disc = q * q * q + r * r;
    let shift = p2 / 3.0;
    let mut roots = if disc <= 0.0 && q < 0.0 {
        let theta = (r / (-q * q * q).sqrt()).clamp(-1.0, 1.0).acos();
        let amp = 2.0 * (-q).sqrt();
        vec![
            amp * (theta / 3.0).cos() - shift,
            amp * ((theta + TAU) / 3.0).cos() - shift,
            amp * ((theta + 2.0 * TAU) / 3.0).cos() - shift,
        ]
    } else {
        let s_disc = disc.max(0.0).sqrt();
        vec![(r + s_disc).cbrt() + (r - s_disc).cbrt() - shift]
    };
    for x in &mut roots {
        for _ in 0..4 {
            let fx = ((*x + p2) * *x + p1) * *x + p0;
            let dfx = (3.0 * *x + 2.0 * p2) * *x + p1;
            if dfx.abs() > 1e-15 {
                *x -= fx / dfx;
            }
        }
    }
    roots
}

fn nullspace_3x3(mut m: Mat3, lambda: f64) -> Option<[f64; 3]> {
    for (i, row) in m.iter_mut().enumerate() {
        row[i] -= lambda;
    }
    let pairs = [(0, 1), (0, 2), (1, 2)];
    let mut best = ([0.0; 3], 0.0);
    for (i, j) in pairs {
        let (r0, r1) = (m[i], m[j]);
        let c = [
            r0[1] * r1[2] - r0[2] * r1[1],
            r0[2] * r1[0] - r0[0] * r1[2],
            r0[0] * r1[1] - r0[1] * r1[0],
        ];
        let n2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if n2 > best.1 {
            best = (c, n2);
        }
    }
    let n = best.1.sqrt();
    if !n.is_finite() || n <= 1e-12 {
        return None;
    }
    let mut v = [best.0[0] / n, best.0[1] / n, best.0[2] / n];
    if v[0] < 0.0 {
        v = [-v[0], -v[1], -v[2]];
    }
    Some(v)
}

pub(crate) fn conic_to_geometric(
    a1: [f64; 3],
    a2: [f64; 3],
    mx: f64,
    my: f64,
    scale: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let (a, b, c) = (a1[0], a1[1], a1[2]);
    let (d, e, f) = (a2[0], a2[1], a2[2]);
    let disc = 4.0 * a * c - b * b;
    if !disc.is_finite() || disc <= 1e-12 {
        return None;
    }
    let uc = (b * e - 2.0 * c * d) / disc;
    let vc = (b * d - 2.0 * a * e) / disc;
    let f_c = a * uc * uc + b * uc * vc + c * vc * vc + d * uc + e * vc + f;
    if !f_c.is_finite() || f_c >= -1e-12 {
        return None;
    }
    let mut theta = 0.5 * b.atan2(a - c);
    let (ct, st) = (theta.cos(), theta.sin());
    let a_rot = a * ct * ct + b * ct * st + c * st * st;
    let c_rot = a * st * st - b * ct * st + c * ct * ct;
    if a_rot <= 1e-12 || c_rot <= 1e-12 {
        return None;
    }
    let mut rx = scale * (-f_c / a_rot).sqrt();
    let mut ry = scale * (-f_c / c_rot).sqrt();
    if rx < ry {
        std::mem::swap(&mut rx, &mut ry);
        theta += FRAC_PI_2;
    }
    let (cx, cy) = (mx + scale * uc, my + scale * vc);
    if [cx, cy, rx, ry, theta].iter().all(|v| v.is_finite()) {
        Some((cx, cy, rx, ry, theta.rem_euclid(PI)))
    } else {
        None
    }
}
