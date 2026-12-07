//! Normal-equation assembly and damped 10x10 linear solver for Joint LM.

use kurva_types::{BezierSegment, Point2D};

use crate::green_cov::{oklab_and_dcov, OklabImage};
use crate::green_jacobian::accumulate_cubic_window_jacobian;
use crate::simvc::pair_simvc_g2_residuals;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn assemble_pair_normal_eqs(
    a: &BezierSegment,
    b: &BezierSegment,
    ll: [f64; 3],
    rl: [f64; 3],
    base_cov: &[f64],
    orig_cov: &[f64],
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    target: &OklabImage,
    w_mvc: f64,
    w_g2: f64,
    cur_cov: &mut [f64],
    cur_dcov: &mut [[f64; 8]],
    dcov_b: &mut [[f64; 8]],
) -> Option<(f64, [[f64; 10]; 10], [f64; 10])> {
    cur_cov.fill(0.0);
    cur_dcov.fill([0.0; 8]);
    dcov_b.fill([0.0; 8]);
    accumulate_cubic_window_jacobian(a, 1.0, x0, y0, win_w, win_h, cur_cov, cur_dcov);
    accumulate_cubic_window_jacobian(b, 1.0, x0, y0, win_w, win_h, cur_cov, dcov_b);

    let (mut h, mut g, mut cost) = ([[0.0_f64; 10]; 10], [0.0_f64; 10], 0.0);
    for wy in 0..win_h {
        let py = y0 + wy;
        for wx in 0..win_w {
            let idx = wy * win_w + wx;
            let cov_l = base_cov[idx] - (cur_cov[idx] - orig_cov[idx]);
            let (pred, dlab) = oklab_and_dcov(cov_l, ll, rl);
            let tgt = target.target_lab[py * target.width + (x0 + wx)];
            let res = [pred[0] - tgt[0], pred[1] - tgt[1], pred[2] - tgt[2]];
            cost += res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
            let j_cov = [
                -cur_dcov[idx][2],
                -cur_dcov[idx][3],
                -cur_dcov[idx][4],
                -cur_dcov[idx][5],
                -(cur_dcov[idx][6] + dcov_b[idx][0]),
                -(cur_dcov[idx][7] + dcov_b[idx][1]),
                -dcov_b[idx][2],
                -dcov_b[idx][3],
                -dcov_b[idx][4],
                -dcov_b[idx][5],
            ];
            for (c, &dc) in dlab.iter().enumerate() {
                if dc.abs() <= 1.0e-12 {
                    continue;
                }
                for i in 0..10 {
                    let ji = dc * j_cov[i];
                    g[i] += ji * res[c];
                    for j in i..10 {
                        h[i][j] += ji * (dc * j_cov[j]);
                    }
                }
            }
        }
    }
    let mut r0 = [0.0_f64; 15];
    pair_simvc_g2_residuals(a, b, w_mvc, w_g2, &mut r0);
    cost += r0.iter().map(|v| v * v).sum::<f64>();
    let coords = pack_pair(*a, *b);
    for d in 0..10 {
        let mut cp = coords;
        cp[d] += 1.0e-5;
        let (ap, bp) = unpack_pair(*a, *b, &cp);
        let mut rp = [0.0_f64; 15];
        pair_simvc_g2_residuals(&ap, &bp, w_mvc, w_g2, &mut rp);
        for m in 0..15 {
            let jmd = (rp[m] - r0[m]) / 1.0e-5;
            g[d] += jmd * r0[m];
            h[d][d] += jmd * jmd;
        }
    }
    for i in 0..10 {
        for j in 0..i {
            h[i][j] = h[j][i];
        }
    }
    cost.is_finite().then_some((cost, h, g))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_pair_cost(
    a: &BezierSegment,
    b: &BezierSegment,
    ll: [f64; 3],
    rl: [f64; 3],
    base_cov: &[f64],
    orig_cov: &[f64],
    x0: usize,
    y0: usize,
    win_w: usize,
    win_h: usize,
    target: &OklabImage,
    w_mvc: f64,
    w_g2: f64,
    cur_cov: &mut [f64],
    cur_dcov: &mut [[f64; 8]],
) -> Option<f64> {
    cur_cov.fill(0.0);
    accumulate_cubic_window_jacobian(a, 1.0, x0, y0, win_w, win_h, cur_cov, cur_dcov);
    accumulate_cubic_window_jacobian(b, 1.0, x0, y0, win_w, win_h, cur_cov, cur_dcov);
    let mut cost = 0.0;
    for wy in 0..win_h {
        let py = y0 + wy;
        for wx in 0..win_w {
            let idx = wy * win_w + wx;
            let cov_l = base_cov[idx] - (cur_cov[idx] - orig_cov[idx]);
            let (pred, _) = oklab_and_dcov(cov_l, ll, rl);
            let tgt = target.target_lab[py * target.width + (x0 + wx)];
            cost += (pred[0] - tgt[0]).powi(2)
                + (pred[1] - tgt[1]).powi(2)
                + (pred[2] - tgt[2]).powi(2);
        }
    }
    let mut r_mvc = [0.0_f64; 15];
    pair_simvc_g2_residuals(a, b, w_mvc, w_g2, &mut r_mvc);
    cost += r_mvc.iter().map(|v| v * v).sum::<f64>();
    cost.is_finite().then_some(cost)
}

pub(crate) fn solve_damped_10x10(
    h: &[[f64; 10]; 10],
    g: &[f64; 10],
    lambda: f64,
) -> Option<[f64; 10]> {
    let (mut a, mut b) = (*h, [0.0_f64; 10]);
    for i in 0..10 {
        a[i][i] += lambda * h[i][i].max(1.0e-5) + 1.0e-7;
        b[i] = -g[i];
    }
    for col in 0..10 {
        let mut piv = col;
        for r in (col + 1)..10 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() <= 1.0e-12 || !a[piv][col].is_finite() {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..10 {
            let f = a[r][col] * inv;
            for c in col..10 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 10];
    for r in (0..10).rev() {
        x[r] = (b[r] - ((r + 1)..10).map(|c| a[r][c] * x[c]).sum::<f64>()) / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
pub(crate) fn pack_pair(a: BezierSegment, b: BezierSegment) -> [f64; 10] {
    [
        a.p1.x, a.p1.y, a.p2.x, a.p2.y, a.p3.x, a.p3.y, b.p1.x, b.p1.y, b.p2.x, b.p2.y,
    ]
}

#[inline]
pub(crate) fn unpack_pair(
    s0: BezierSegment,
    s1: BezierSegment,
    c: &[f64; 10],
) -> (BezierSegment, BezierSegment) {
    let knot = Point2D::new(c[4], c[5]);
    (
        BezierSegment {
            p0: s0.p0,
            p1: Point2D::new(c[0], c[1]),
            p2: Point2D::new(c[2], c[3]),
            p3: knot,
        },
        BezierSegment {
            p0: knot,
            p1: Point2D::new(c[6], c[7]),
            p2: Point2D::new(c[8], c[9]),
            p3: s1.p3,
        },
    )
}
