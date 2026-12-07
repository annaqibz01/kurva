//! Discontinuity-Aware Mumford-Shah gradient orientation, radial focus, and 1D stop placement.

use kurva_types::{ColorRgb, FillStyle, Point2D};

use crate::oklab;

const MS_ALPHA: f64 = 1.0;
const MS_LAMBDA_EDGE: f64 = 0.04;
const MS_STOP_PENALTY: f64 = 0.00035;

/// Fit a multi-stop linear or radial Oklab gradient using Discontinuity-Aware Mumford-Shah.
pub fn fit_mumford_shah_gradient(pts: &[(f64, f64, [f32; 3])]) -> Option<FillStyle> {
    if pts.len() < 12 {
        return None;
    }
    let (dir, smooth_mask) = structure_tensor_direction(pts);
    let mut lin_proj: Vec<(f64, [f32; 3])> = pts
        .iter()
        .enumerate()
        .filter(|(i, _)| smooth_mask[*i])
        .map(|(_, &(x, y, lab))| (x * dir.0 + y * dir.1, lab))
        .collect();
    if lin_proj.len() < 8 {
        lin_proj = pts
            .iter()
            .map(|&(x, y, lab)| (x * dir.0 + y * dir.1, lab))
            .collect();
    }
    let (t_min, t_max) = min_max_t(&lin_proj)?;
    let span = (t_max - t_min).max(1.0e-6);
    let norm_lin: Vec<(f64, [f32; 3])> = lin_proj
        .iter()
        .map(|&(t, lab)| (((t - t_min) / span).clamp(0.0, 1.0), lab))
        .collect();
    let lin_stops = detect_1d_ms_stops(&norm_lin, MS_STOP_PENALTY, 5);
    let lin_mse = eval_1d_stops_mse(&norm_lin, &lin_stops);

    if let Some((cx, cy, rad_max, rad_proj)) = fit_radial_profile(pts, &smooth_mask) {
        let rad_stops = detect_1d_ms_stops(&rad_proj, MS_STOP_PENALTY, 5);
        let rad_mse = eval_1d_stops_mse(&rad_proj, &rad_stops);
        if rad_mse < lin_mse * 0.88 && rad_stops.len() >= 2 {
            return Some(FillStyle::RadialGradient {
                center: Point2D::new(cx, cy),
                radius: rad_max.max(1.0),
                stops: rad_stops,
                opacity: 1.0,
            });
        }
    }

    if lin_stops.len() >= 2 {
        let start = Point2D::new(dir.0 * t_min, dir.1 * t_min);
        let end = Point2D::new(dir.0 * t_max, dir.1 * t_max);
        return Some(FillStyle::LinearGradient {
            start,
            end,
            stops: lin_stops,
            opacity: 1.0,
        });
    }
    None
}

/// 1D Mumford-Shah piecewise-linear stop placement on normalized `(t in [0, 1], lab)` samples.
pub fn detect_1d_ms_stops(
    profile: &[(f64, [f32; 3])],
    lambda_stop: f64,
    max_stops: usize,
) -> Vec<(f64, ColorRgb)> {
    const BINS: usize = 16;
    let mut sum_lab = [[0.0_f64; 3]; BINS];
    let mut counts = [0usize; BINS];
    for &(t, lab) in profile {
        let b = ((t.clamp(0.0, 1.0) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
        sum_lab[b][0] += f64::from(lab[0]);
        sum_lab[b][1] += f64::from(lab[1]);
        sum_lab[b][2] += f64::from(lab[2]);
        counts[b] += 1;
    }
    let mut knots: Vec<(f64, [f32; 3])> = Vec::new();
    for b in 0..BINS {
        if counts[b] > 0 {
            let c = counts[b] as f64;
            knots.push((
                b as f64 / (BINS - 1) as f64,
                [
                    (sum_lab[b][0] / c) as f32,
                    (sum_lab[b][1] / c) as f32,
                    (sum_lab[b][2] / c) as f32,
                ],
            ));
        }
    }
    if knots.len() < 2 {
        return Vec::new();
    }
    let mut active = vec![0usize, knots.len() - 1];
    while active.len() < max_stops.max(2) {
        let cur_err = piecewise_err(&knots, &active);
        let mut best_idx = None;
        let mut best_gain = lambda_stop;
        for cand in 1..(knots.len() - 1) {
            if active.contains(&cand) {
                continue;
            }
            let mut trial = active.clone();
            trial.push(cand);
            trial.sort_unstable();
            let gain = cur_err - piecewise_err(&knots, &trial);
            if gain > best_gain {
                best_gain = gain;
                best_idx = Some(cand);
            }
        }
        let Some(idx) = best_idx else { break };
        active.push(idx);
        active.sort_unstable();
    }
    active
        .into_iter()
        .map(|i| (knots[i].0, oklab::to_srgb(knots[i].1)))
        .collect()
}

fn structure_tensor_direction(pts: &[(f64, f64, [f32; 3])]) -> ((f64, f64), Vec<bool>) {
    let mut smooth = vec![true; pts.len()];
    let (mut jxx, mut jxy, mut jyy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &(xi, yi, li)) in pts.iter().enumerate() {
        let (mut bx, mut by, mut dxm, mut dym) = (0.0_f64, 0.0_f64, f64::INFINITY, f64::INFINITY);
        let lo = i.saturating_sub(128);
        let hi = (i + 128).min(pts.len());
        for (j, &(xj, yj, lj)) in pts[lo..hi].iter().enumerate() {
            if lo + j == i {
                continue;
            }
            let (dx, dy) = (xj - xi, yj - yi);
            let d = dx.hypot(dy);
            let dl = f64::from(lj[0] - li[0]);
            if dx.abs() > 0.5 && d < dxm {
                dxm = d;
                bx = dl / dx;
            }
            if dy.abs() > 0.5 && d < dym {
                dym = d;
                by = dl / dy;
            }
        }
        if MS_ALPHA * (bx * bx + by * by) >= MS_LAMBDA_EDGE {
            smooth[i] = false;
        } else {
            jxx += bx * bx;
            jxy += bx * by;
            jyy += by * by;
        }
    }
    let theta = 0.5 * (2.0 * jxy).atan2(jxx - jyy);
    ((theta.cos(), theta.sin()), smooth)
}

type RadialProfile = (f64, f64, f64, Vec<(f64, [f32; 3])>);

fn fit_radial_profile(pts: &[(f64, f64, [f32; 3])], smooth: &[bool]) -> Option<RadialProfile> {
    let (mut cx, mut cy, mut w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &(x, y, lab)) in pts.iter().enumerate() {
        if !smooth[i] {
            continue;
        }
        let w = (1.0 - f64::from(lab[0])).max(0.05);
        cx += x * w;
        cy += y * w;
        w_sum += w;
    }
    if w_sum <= 1.0e-6 {
        return None;
    }
    cx /= w_sum;
    cy /= w_sum;
    let max_r = pts
        .iter()
        .map(|&(x, y, _)| (x - cx).hypot(y - cy))
        .fold(0.0_f64, f64::max);
    if max_r < 2.0 {
        return None;
    }
    let proj = pts
        .iter()
        .map(|&(x, y, lab)| (((x - cx).hypot(y - cy) / max_r).clamp(0.0, 1.0), lab))
        .collect();
    Some((cx, cy, max_r, proj))
}

fn piecewise_err(knots: &[(f64, [f32; 3])], active: &[usize]) -> f64 {
    let mut err = 0.0_f64;
    for win in active.windows(2) {
        let ((t0, c0), (t1, c1)) = (knots[win[0]], knots[win[1]]);
        let span = (t1 - t0).max(1.0e-6);
        for &(tk, ck) in &knots[(win[0] + 1)..win[1]] {
            let u = ((tk - t0) / span) as f32;
            for ch in 0..3 {
                let d = f64::from(ck[ch] - (c0[ch] + u * (c1[ch] - c0[ch])));
                err += d * d;
            }
        }
    }
    err
}

fn eval_1d_stops_mse(profile: &[(f64, [f32; 3])], stops: &[(f64, ColorRgb)]) -> f64 {
    if profile.is_empty() || stops.len() < 2 {
        return f64::INFINITY;
    }
    let labs: Vec<(f64, [f32; 3])> = stops
        .iter()
        .map(|&(t, c)| (t, oklab::from_srgb(c)))
        .collect();
    let mut sum = 0.0_f64;
    for &(t, target) in profile {
        let pred = sample_stops(&labs, t);
        for ch in 0..3 {
            let d = f64::from(target[ch] - pred[ch]);
            sum += d * d;
        }
    }
    sum / profile.len() as f64
}

fn sample_stops(stops: &[(f64, [f32; 3])], t: f64) -> [f32; 3] {
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let u = ((t - w[0].0) / (w[1].0 - w[0].0).max(1.0e-6)) as f32;
            return [
                w[0].1[0] + u * (w[1].1[0] - w[0].1[0]),
                w[0].1[1] + u * (w[1].1[1] - w[0].1[1]),
                w[0].1[2] + u * (w[1].1[2] - w[0].1[2]),
            ];
        }
    }
    stops[stops.len() - 1].1
}

fn min_max_t(proj: &[(f64, [f32; 3])]) -> Option<(f64, f64)> {
    let (lo, hi) = proj
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(t, _)| {
            (a.min(t), b.max(t))
        });
    (hi - lo > 1.0e-6).then_some((lo, hi))
}
