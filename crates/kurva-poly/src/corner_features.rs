//! Deterministic 36-feature rotation-, scale-, and reflection-invariant corner
//! descriptor over a 9-vertex neighborhood (`v[-4..=+4]`) plus `OklabSoaBuffer` cues.

use std::f64::consts::PI;

use kurva_color::kmlp_loader::fnv1a_64_feature_names;
use kurva_color::OklabSoaBuffer;
use kurva_types::Point2D;

use crate::corner_oklab::{extract_oklab_cues, sanitize};

const EPS_LEN: f64 = 1.0e-6;

#[rustfmt::skip]
pub const CORNER_FEATURE_NAMES: [&str; 36] = [
    "theta_1hop_m2", "theta_1hop_m1", "theta_1hop_0", "theta_1hop_p1", "theta_1hop_p2",
    "theta_2hop_m1", "theta_2hop_0", "theta_2hop_p1",
    "theta_3hop_m1", "theta_3hop_0", "theta_3hop_p1",
    "theta_4hop_0", "theta_6hop_0",
    "straight_2hop", "straight_3hop_sym", "straight_4hop", "straight_6hop",
    "log_arm_ratio_1hop", "log_arm_ratio_2hop", "log_arm_ratio_4hop",
    "norm_arm_1hop", "norm_arm_2hop", "norm_arm_4hop",
    "max_lat_dev_2hop", "signed_area_2hop", "max_lat_dev_4hop", "signed_area_4hop",
    "lat_asym_2hop", "lat_asym_4hop",
    "chamfer_ratio", "bevel_theta_m1", "bevel_theta_p1", "bevel_sum",
    "oklab_grad_mag", "edge_transition_width", "structure_tensor_eig_ratio",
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

fn lateral_stats(pts: &[Point2D<f64>], sign: f64) -> (f64, f64) {
    let n = pts.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let a = pts[0];
    let b = pts[n - 1];
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let chord = dx.hypot(dy);
    if chord <= EPS_LEN || !chord.is_finite() {
        return (0.0, 0.0);
    }
    let mut max_dev = 0.0f64;
    let mut area2 = 0.0f64;
    for i in 0..n {
        let px = pts[i].x - a.x;
        let py = pts[i].y - a.y;
        let dev = (dx * py - dy * px).abs() / chord;
        if dev > max_dev {
            max_dev = dev;
        }
        if i + 1 < n {
            let p1 = pts[i];
            let p2 = pts[i + 1];
            area2 += (p1.x - a.x) * (p2.y - a.y) - (p2.x - a.x) * (p1.y - a.y);
        }
    }
    (
        (max_dev / (chord + EPS_LEN)).clamp(0.0, 1.0),
        (sign * area2 / (chord * chord + EPS_LEN)).clamp(-1.0, 1.0),
    )
}

/// Build a 9-vertex neighborhood centered at `pts[idx]`.
pub fn build_window_from_chain(
    pts: &[Point2D<f64>],
    idx: usize,
    is_closed: bool,
) -> [Point2D<f64>; 9] {
    let n = pts.len();
    if n == 0 {
        return [Point2D::new(0.0, 0.0); 9];
    }
    let mut win = [pts[idx.min(n - 1)]; 9];
    for (slot, off) in win.iter_mut().zip(-4..=4_isize) {
        let target = if is_closed {
            ((idx as isize + off).rem_euclid(n as isize)) as usize
        } else {
            (idx as isize + off).clamp(0, n as isize - 1) as usize
        };
        *slot = pts[target];
    }
    win
}

/// Extract 36 rotation-, scale-, and reflection-invariant features from `v[-4..=+4]` and optional `OklabSoaBuffer`.
pub fn extract_corner_36(v: &[Point2D<f64>; 9], oklab: Option<&OklabSoaBuffer>) -> [f32; 36] {
    let t_raw = [
        signed_turn(v[1], v[2], v[3]),
        signed_turn(v[2], v[3], v[4]),
        signed_turn(v[3], v[4], v[5]),
        signed_turn(v[4], v[5], v[6]),
        signed_turn(v[5], v[6], v[7]),
        signed_turn(v[0], v[2], v[4]),
        signed_turn(v[2], v[4], v[6]),
        signed_turn(v[4], v[6], v[8]),
        signed_turn(v[0], v[3], v[6]),
        signed_turn(v[1], v[4], v[7]),
        signed_turn(v[2], v[5], v[8]),
        signed_turn(v[0], v[4], v[8]),
        signed_turn_vecs(
            v[3].x - v[0].x,
            v[3].y - v[0].y,
            v[8].x - v[5].x,
            v[8].y - v[5].y,
        ),
    ];
    let ref_t = [t_raw[2], t_raw[6], t_raw[9], t_raw[1]]
        .into_iter()
        .find(|t| t.abs() > 1.0e-6)
        .unwrap_or(1.0);
    let sign = if ref_t >= 0.0 { 1.0 } else { -1.0 };

    let mut feat = [0.0f32; 36];
    for (i, &t) in t_raw.iter().enumerate() {
        feat[i] = sanitize((sign * t) / PI, -1.0, 1.0);
    }
    feat[13] = sanitize(
        seg_len(v[3], v[5]) / (poly_len(&v[3..=5]) + EPS_LEN),
        0.0,
        1.0,
    );
    let s3_l = seg_len(v[1], v[4]) / (poly_len(&v[1..=4]) + EPS_LEN);
    let s3_r = seg_len(v[4], v[7]) / (poly_len(&v[4..=7]) + EPS_LEN);
    feat[14] = sanitize(0.5 * (s3_l + s3_r), 0.0, 1.0);
    feat[15] = sanitize(
        seg_len(v[2], v[6]) / (poly_len(&v[2..=6]) + EPS_LEN),
        0.0,
        1.0,
    );
    feat[16] = sanitize(
        seg_len(v[1], v[7]) / (poly_len(&v[1..=7]) + EPS_LEN),
        0.0,
        1.0,
    );

    let mut segs = [0.0f64; 8];
    for i in 0..8 {
        segs[i] = seg_len(v[i], v[i + 1]);
    }
    let mut sorted = segs;
    sorted.sort_by(f64::total_cmp);
    let l_med = 0.5 * (sorted[3] + sorted[4]);
    let (l_in1, l_out1) = (segs[3], segs[4]);
    let (l_in2, l_out2) = (seg_len(v[2], v[4]), seg_len(v[4], v[6]));
    let (l_in4, l_out4) = (seg_len(v[0], v[4]), seg_len(v[4], v[8]));
    feat[17] = sanitize(
        ((l_in1 + EPS_LEN) / (l_out1 + EPS_LEN)).ln().tanh(),
        -1.0,
        1.0,
    );
    feat[18] = sanitize(
        ((l_in2 + EPS_LEN) / (l_out2 + EPS_LEN)).ln().tanh(),
        -1.0,
        1.0,
    );
    feat[19] = sanitize(
        ((l_in4 + EPS_LEN) / (l_out4 + EPS_LEN)).ln().tanh(),
        -1.0,
        1.0,
    );
    feat[20] = sanitize(
        (0.5 * (l_in1 + l_out1)) / (l_med + EPS_LEN) * 0.25,
        0.0,
        1.0,
    );
    feat[21] = sanitize(
        (0.5 * (l_in2 + l_out2)) / (2.0 * l_med + EPS_LEN) * 0.25,
        0.0,
        1.0,
    );
    feat[22] = sanitize(
        (0.5 * (l_in4 + l_out4)) / (4.0 * l_med + EPS_LEN) * 0.25,
        0.0,
        1.0,
    );

    let (dev2, area2) = lateral_stats(&v[2..=6], sign);
    let (dev4, area4) = lateral_stats(v, sign);
    feat[23] = sanitize(dev2, 0.0, 1.0);
    feat[24] = sanitize(area2, -1.0, 1.0);
    feat[25] = sanitize(dev4, 0.0, 1.0);
    feat[26] = sanitize(area4, -1.0, 1.0);

    let (dl2, _) = lateral_stats(&[v[2], v[3], v[6]], sign);
    let (dr2, _) = lateral_stats(&[v[2], v[5], v[6]], sign);
    feat[27] = sanitize((dl2 - dr2) / (dl2 + dr2 + EPS_LEN), -1.0, 1.0);
    let (dl4, _) = lateral_stats(&[v[0], v[1], v[2], v[3], v[8]], sign);
    let (dr4, _) = lateral_stats(&[v[0], v[5], v[6], v[7], v[8]], sign);
    feat[28] = sanitize((dl4 - dr4) / (dl4 + dr4 + EPS_LEN), -1.0, 1.0);

    feat[29] = sanitize(
        (l_in1 + l_out1) / (segs[2] + segs[5] + EPS_LEN) * 0.5,
        0.0,
        1.0,
    );
    feat[30] = sanitize(t_raw[1].abs() / PI, 0.0, 1.0);
    feat[31] = sanitize(t_raw[3].abs() / PI, 0.0, 1.0);
    feat[32] = 0.5 * (feat[30] + feat[31]);
    let cues = extract_oklab_cues(v[4], oklab);
    feat[33..36].copy_from_slice(&cues);
    feat
}
