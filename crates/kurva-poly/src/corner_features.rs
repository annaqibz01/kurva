//! Deterministic 48-feature rotation-, scale-, and reflection-invariant corner
//! descriptor over a 17-vertex neighborhood (`P[-8..=+8]`) plus `OklabSoaBuffer` cues.

use std::f64::consts::PI;

use kurva_color::kmlp_loader::fnv1a_64_feature_names;
use kurva_color::OklabSoaBuffer;
use kurva_types::Point2D;

use crate::corner_oklab::{extract_oklab_cues, sanitize};

const EPS_LEN: f64 = 1.0e-6;

#[rustfmt::skip]
pub const CORNER_FEATURE_NAMES: [&str; 48] = [
    "turn_1hop_m7", "turn_1hop_m6", "turn_1hop_m5", "turn_1hop_m4",
    "turn_1hop_m3", "turn_1hop_m2", "turn_1hop_m1", "turn_1hop_0",
    "turn_1hop_p1", "turn_1hop_p2", "turn_1hop_p3", "turn_1hop_p4",
    "turn_1hop_p5", "turn_1hop_p6", "turn_1hop_p7",
    "turn_2hop_m6", "turn_2hop_m5", "turn_2hop_m4", "turn_2hop_m3",
    "turn_2hop_m2", "turn_2hop_m1", "turn_2hop_0",
    "turn_2hop_p1", "turn_2hop_p2", "turn_2hop_p3", "turn_2hop_p4",
    "turn_2hop_p5", "turn_2hop_p6",
    "turn_4hop_m3", "turn_4hop_m2", "turn_4hop_m1", "turn_4hop_0",
    "turn_4hop_p1", "turn_4hop_p2", "turn_4hop_p3",
    "turn_8hop_0", "arm_ratio_4hop", "arm_ratio_8hop",
    "straight_left_4hop", "straight_right_4hop", "straight_left_8hop", "straight_right_8hop",
    "lat_dev_2hop", "lat_dev_4hop", "chamfer_ratio",
    "oklab_grad_mag", "oklab_edge_width", "oklab_tensor_ratio",
];

pub const CORNER_SCHEMA_HASH: u64 = fnv1a_64_feature_names(&CORNER_FEATURE_NAMES);

#[inline]
fn seg_len(a: Point2D<f64>, b: Point2D<f64>) -> f64 {
    let d = (b.x - a.x).hypot(b.y - a.y);
    if d.is_finite() {
        d
    } else {
        0.0
    }
}

#[inline]
fn signed_turn_vecs(ux: f64, uy: f64, vx: f64, vy: f64) -> f64 {
    let lu = ux.hypot(uy);
    let lv = vx.hypot(vy);
    if lu <= 1.0e-9 || lv <= 1.0e-9 || !lu.is_finite() || !lv.is_finite() {
        return 0.0;
    }
    let cross = ux * vy - uy * vx;
    let dot = ux * vx + uy * vy;
    cross.atan2(dot)
}

#[inline]
fn signed_turn(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    signed_turn_vecs(b.x - a.x, b.y - a.y, c.x - b.x, c.y - b.y)
}

fn poly_len(pts: &[Point2D<f64>]) -> f64 {
    pts.windows(2).map(|w| seg_len(w[0], w[1])).sum()
}

#[inline]
fn signed_lat_dev(a: Point2D<f64>, b: Point2D<f64>, p: Point2D<f64>, s: f64, l_norm: f64) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let chord = dx.hypot(dy);
    let cross = dx * (p.y - a.y) - dy * (p.x - a.x);
    s * (cross / (chord + EPS_LEN)) / l_norm
}

fn compute_chamfer_ratio(v: &[Point2D<f64>; 17]) -> f64 {
    let (pm3, pm1, p0, pp1, pp3) = (v[5], v[7], v[8], v[9], v[11]);
    let d1x = pm1.x - pm3.x;
    let d1y = pm1.y - pm3.y;
    let d2x = pp1.x - pp3.x;
    let d2y = pp1.y - pp3.y;
    let det = d1x * d2y - d1y * d2x;
    if det.abs() < 1.0e-5 || !det.is_finite() {
        return 0.0;
    }
    let bx = pp1.x - pm1.x;
    let by = pp1.y - pm1.y;
    let t = (bx * d2y - by * d2x) / det;
    let ix = pm1.x + t * d1x;
    let iy = pm1.y + t * d1y;
    let dist = (ix - p0.x).hypot(iy - p0.y);
    let denom = seg_len(pp1, pm1) + EPS_LEN;
    (dist / denom).clamp(0.0, 4.0)
}

/// Build a 17-vertex neighborhood `P[-8..=+8]` centered at `pts[idx]`.
pub fn build_window_from_chain(
    pts: &[Point2D<f64>],
    idx: usize,
    is_closed: bool,
) -> [Point2D<f64>; 17] {
    let n = pts.len();
    if n == 0 {
        return [Point2D::new(0.0, 0.0); 17];
    }
    let mut win = [pts[idx.min(n - 1)]; 17];
    for (slot, off) in win.iter_mut().zip(-8..=8_isize) {
        let target = if is_closed {
            ((idx as isize + off).rem_euclid(n as isize)) as usize
        } else {
            (idx as isize + off).clamp(0, n as isize - 1) as usize
        };
        *slot = pts[target];
    }
    win
}

/// Extract 48 rotation-, scale-, and reflection-invariant features from `P[-8..=+8]` and optional `OklabSoaBuffer`.
pub fn extract_corner_48(v: &[Point2D<f64>; 17], oklab: Option<&OklabSoaBuffer>) -> [f32; 48] {
    let theta_0 = signed_turn(v[7], v[8], v[9]);
    let s = if theta_0 >= 0.0 { 1.0 } else { -1.0 };
    let l_norm = (1.0 / 8.0) * poly_len(&v[4..=12]) + EPS_LEN;

    let mut feat = [0.0f32; 48];
    for (i, k) in (1..=15usize).enumerate() {
        feat[i] = sanitize((s * signed_turn(v[k - 1], v[k], v[k + 1])) / PI, -1.0, 1.0);
    }
    for (i, k) in (2..=14usize).enumerate() {
        feat[15 + i] = sanitize((s * signed_turn(v[k - 2], v[k], v[k + 2])) / PI, -1.0, 1.0);
    }
    for (i, k) in (5..=11usize).enumerate() {
        feat[28 + i] = sanitize((s * signed_turn(v[k - 4], v[k], v[k + 4])) / PI, -1.0, 1.0);
    }
    feat[35] = sanitize((s * signed_turn(v[0], v[8], v[16])) / PI, -1.0, 1.0);

    let d_m4 = seg_len(v[8], v[4]);
    let d_p4 = seg_len(v[12], v[8]);
    let d_m8 = seg_len(v[8], v[0]);
    let d_p8 = seg_len(v[16], v[8]);
    feat[36] = sanitize(d_m4 / (d_p4 + d_m4 + EPS_LEN), 0.0, 1.0);
    feat[37] = sanitize(d_m8 / (d_p8 + d_m8 + EPS_LEN), 0.0, 1.0);

    feat[38] = sanitize(d_m4 / (poly_len(&v[4..=8]) + EPS_LEN), 0.0, 1.0);
    feat[39] = sanitize(d_p4 / (poly_len(&v[8..=12]) + EPS_LEN), 0.0, 1.0);
    feat[40] = sanitize(d_m8 / (poly_len(&v[0..=8]) + EPS_LEN), 0.0, 1.0);
    feat[41] = sanitize(d_p8 / (poly_len(&v[8..=16]) + EPS_LEN), 0.0, 1.0);

    feat[42] = sanitize(signed_lat_dev(v[6], v[10], v[8], s, l_norm), -8.0, 8.0);
    feat[43] = sanitize(signed_lat_dev(v[4], v[12], v[8], s, l_norm), -8.0, 8.0);
    feat[44] = sanitize(compute_chamfer_ratio(v), 0.0, 4.0);

    let cues = extract_oklab_cues(v[8], oklab);
    feat[45..48].copy_from_slice(&cues);
    feat
}
