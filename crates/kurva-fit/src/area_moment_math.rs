//! Green's Theorem area-moment prefix monoid and quartic Bezier solver.

use kurva_types::{BezierSegment, Point2D};

use crate::simvc::MAX_HANDLE_RATIO;
use crate::vec2::{add, dot, mul, norm, sub};

/// 5-point Gauss-Legendre nodes and weights on `[0, 1]` (exact up to polynomial degree 9).
const GL5_NODES: [f64; 5] = [
    0.046_910_077_030_668,
    0.230_765_344_947_158,
    0.500_000_000_000_000,
    0.769_234_655_052_842,
    0.953_089_922_969_332,
];
const GL5_WEIGHTS: [f64; 5] = [
    0.118_463_442_528_095,
    0.239_314_335_249_683,
    0.284_444_444_444_444,
    0.239_314_335_249_683,
    0.118_463_442_528_095,
];

/// O(1) monoid prefix sums for signed Green's Theorem area and moments on a polyline.
pub(crate) struct SpanMomentPrefix {
    pts: Vec<Point2D<f64>>,
    twice_area: Vec<f64>,
    six_mx: Vec<f64>,
    six_my: Vec<f64>,
}

impl SpanMomentPrefix {
    /// Precompute prefix sums in `O(N)`.
    pub(crate) fn new(pts: &[Point2D<f64>]) -> Self {
        let n = pts.len();
        let mut twice_area = vec![0.0; n];
        let mut six_mx = vec![0.0; n];
        let mut six_my = vec![0.0; n];
        for i in 0..n.saturating_sub(1) {
            let (a, b) = (pts[i], pts[i + 1]);
            let cross = a.x * b.y - a.y * b.x;
            twice_area[i + 1] = twice_area[i] + cross;
            six_mx[i + 1] = six_mx[i] + (a.x + b.x) * cross;
            six_my[i + 1] = six_my[i] + (a.y + b.y) * cross;
        }
        Self {
            pts: pts.to_vec(),
            twice_area,
            six_mx,
            six_my,
        }
    }

    /// Query `(signed_area_above_chord, x_moment_above_chord)` on sub-span `[i..=j]` in `O(1)`.
    pub(crate) fn local_area_and_x_moment(&self, i: usize, j: usize) -> (f64, f64) {
        if j <= i + 1 {
            return (0.0, 0.0);
        }
        let (pi, pj) = (self.pts[i], self.pts[j]);
        let chord = sub(pj, pi);
        let len = norm(chord);
        if len <= 1.0e-9 {
            return (0.0, 0.0);
        }
        let ex = mul(chord, 1.0 / len);
        let cross_ji = pj.x * pi.y - pj.y * pi.x;
        let area_ccw = 0.5 * ((self.twice_area[j] - self.twice_area[i]) + cross_ji);
        let mx_g = ((self.six_mx[j] - self.six_mx[i]) + (pj.x + pi.x) * cross_ji) / 6.0;
        let my_g = ((self.six_my[j] - self.six_my[i]) + (pj.y + pi.y) * cross_ji) / 6.0;
        let mx_local = -((mx_g - pi.x * area_ccw) * ex.x + (my_g - pi.y * area_ccw) * ex.y);
        (-area_ccw, mx_local)
    }
}

/// Fit a single cubic Bezier matching `(area, x_moment)` with endpoint unit tangents `(t0, t1)`.
///
/// Returns `(segment, max_arm_ratio)` with arm-length bump clamping at `0.85`.
pub(crate) fn solve_area_moment_cubic(
    p0: Point2D<f64>,
    p3: Point2D<f64>,
    t0: Point2D<f64>,
    t1: Point2D<f64>,
    target_area: f64,
    target_mx: f64,
) -> (BezierSegment, f64) {
    let chord = sub(p3, p0);
    let len = norm(chord);
    if len <= 1.0e-9 {
        return (
            BezierSegment {
                p0,
                p1: p0,
                p2: p3,
                p3,
            },
            0.0,
        );
    }
    let ex = mul(chord, 1.0 / len);
    let ey = Point2D::new(-ex.y, ex.x);
    let (c0, s0) = (dot(t0, ex), dot(t0, ey));
    let (c1, s1) = (dot(t1, ex), dot(t1, ey));

    if s0.abs() + s1.abs() <= 1.0e-3 || (c0 <= 0.0 && c1 <= 0.0) {
        let arm = (len / 3.0).min(MAX_HANDLE_RATIO * len);
        let seg = BezierSegment {
            p0,
            p1: add(p0, mul(t0, arm)),
            p2: sub(p3, mul(t1, arm)),
            p3,
        };
        return (seg, arm / len);
    }

    let area_n = target_area / (len * len);
    let mx_n = target_mx / (len * len * len);
    let (a, b) = solve_quartic_arms(c0, s0, c1, s1, area_n, mx_n);
    let raw_ratio = a.max(b);
    let a_clamped = a.clamp(0.02, MAX_HANDLE_RATIO);
    let b_clamped = b.clamp(0.02, MAX_HANDLE_RATIO);
    let seg = BezierSegment {
        p0,
        p1: add(p0, mul(t0, a_clamped * len)),
        p2: sub(p3, mul(t1, b_clamped * len)),
        p3,
    };
    (seg, raw_ratio)
}

fn solve_quartic_arms(c0: f64, s0: f64, c1: f64, s1: f64, area_n: f64, mx_n: f64) -> (f64, f64) {
    let k_cross = c0 * s1 - s0 * c1;
    let b_from_a = |a: f64| -> Option<f64> {
        let denom = -2.0 * s1 + k_cross * a;
        if denom.abs() <= 1.0e-9 {
            return None;
        }
        let num = (20.0 / 3.0) * area_n - 2.0 * s0 * a;
        let b = num / denom;
        (b.is_finite() && (0.01..=1.25).contains(&b)).then_some(b)
    };
    let eval_err = |a: f64| -> Option<(f64, f64)> {
        let b = b_from_a(a)?;
        Some((cubic_x_moment(a, b, c0, s0, c1, s1) - mx_n, b))
    };

    let mut best = (1.0 / 3.0, 1.0 / 3.0, f64::INFINITY);
    let mut prev: Option<(f64, f64)> = None;
    for step in 0..=16 {
        let a = 0.02 + (MAX_HANDLE_RATIO - 0.02) * (step as f64 / 16.0);
        let Some((f, b)) = eval_err(a) else {
            prev = None;
            continue;
        };
        if f.abs() < best.2 {
            best = (a, b, f.abs());
        }
        if let Some((pa, pf)) = prev {
            if pf * f <= 0.0 {
                let (mut lo, mut hi, mut flo) = (pa, a, pf);
                for _ in 0..14 {
                    let mid = 0.5 * (lo + hi);
                    let Some((fmid, bmid)) = eval_err(mid) else {
                        break;
                    };
                    if fmid.abs() < best.2 {
                        best = (mid, bmid, fmid.abs());
                    }
                    if flo * fmid <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                        flo = fmid;
                    }
                }
            }
        }
        prev = Some((a, f));
    }
    (best.0, best.1)
}

#[inline]
fn cubic_x_moment(a: f64, b: f64, c0: f64, s0: f64, c1: f64, s1: f64) -> f64 {
    let (x1, y1) = (a * c0, a * s0);
    let (x2, y2) = (1.0 - b * c1, -b * s1);
    let mut sum = 0.0;
    for (&t, &w) in GL5_NODES.iter().zip(GL5_WEIGHTS.iter()) {
        let u = 1.0 - t;
        let x = 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t;
        let y = 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2;
        let dx = 3.0 * u * u * x1 + 6.0 * u * t * (x2 - x1) + 3.0 * t * t * (1.0 - x2);
        sum += w * x * y * dx;
    }
    sum
}

pub(crate) fn max_span_error(pts: &[Point2D<f64>], seg: &BezierSegment) -> (f64, usize) {
    let mut samples = [Point2D::new(0.0, 0.0); 17];
    for (s, slot) in samples.iter_mut().enumerate() {
        *slot = seg.sample(s as f64 / 16.0);
    }
    let mut best_err = 0.0_f64;
    let mut best_k = pts.len() / 2;
    for (k, &p) in pts
        .iter()
        .enumerate()
        .skip(1)
        .take(pts.len().saturating_sub(2))
    {
        let mut d_min = f64::INFINITY;
        for w in samples.windows(2) {
            let ab = sub(w[1], w[0]);
            let ab_sq = dot(ab, ab);
            let t = if ab_sq <= 1.0e-18 {
                0.0
            } else {
                (dot(sub(p, w[0]), ab) / ab_sq).clamp(0.0, 1.0)
            };
            let d = norm(sub(p, add(w[0], mul(ab, t))));
            if d < d_min {
                d_min = d;
            }
        }
        if d_min > best_err {
            best_err = d_min;
            best_k = k;
        }
    }
    (best_err, best_k)
}

#[inline]
pub(crate) fn rotate_vec(v: Point2D<f64>, rad: f64) -> Point2D<f64> {
    let (s, c) = rad.sin_cos();
    Point2D::new(v.x * c - v.y * s, v.x * s + v.y * c)
}
