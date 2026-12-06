//! Radial Oklab gradient regression and region-interior sampling geometry.

use crate::oklab;
use kurva_types::{DirectedChainRef, FillStyle, GraphRegion, Point2D, VectorGraph};

pub(crate) fn fit_radial(
    pts: &[(f64, f64, [f32; 3])],
    cx: f64,
    cy: f64,
) -> Option<(f64, FillStyle)> {
    let mut max_r = 0.0_f64;
    for &(x, y, _) in pts {
        max_r = max_r.max(((x - cx).powi(2) + (y - cy).powi(2)).sqrt());
    }
    if max_r < 2.0 || !max_r.is_finite() {
        return None;
    }
    let n = pts.len() as f64;
    let (mut sr, mut sr2) = (0.0, 0.0);
    let mut sl = [0.0; 3];
    let mut srl = [0.0; 3];
    for &(x, y, lab) in pts {
        let r = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() / max_r;
        sr += r;
        sr2 += r * r;
        for c in 0..3 {
            let v = f64::from(lab[c]);
            sl[c] += v;
            srl[c] += r * v;
        }
    }
    let denom = n * sr2 - sr * sr;
    if denom.abs() < 1.0e-9 {
        return None;
    }
    let mut a0 = [0.0; 3];
    let mut a1 = [0.0; 3];
    for c in 0..3 {
        a1[c] = (n * srl[c] - sr * sl[c]) / denom;
        a0[c] = (sl[c] - a1[c] * sr) / n;
    }
    let mut mse = 0.0;
    for &(x, y, lab) in pts {
        let r = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() / max_r;
        for c in 0..3 {
            let pred = a0[c] + a1[c] * r;
            mse += (f64::from(lab[c]) - pred).powi(2);
        }
    }
    let rmse = (mse / n).sqrt();
    let stops = [0.0, 0.25, 0.5, 0.75, 1.0]
        .into_iter()
        .map(|s| {
            (
                s,
                oklab::to_srgb([
                    (a0[0] + a1[0] * s) as f32,
                    (a0[1] + a1[1] * s) as f32,
                    (a0[2] + a1[2] * s) as f32,
                ]),
            )
        })
        .collect();
    Some((
        rmse,
        FillStyle::RadialGradient {
            center: Point2D::new(cx, cy),
            radius: max_r,
            stops,
            opacity: 1.0,
        },
    ))
}

pub(crate) fn region_bbox(
    graph: &VectorGraph,
    r_idx: usize,
    w: usize,
    h: usize,
) -> Option<(usize, usize, usize, usize)> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for dref in &graph.regions[r_idx].outer {
        for p in &graph.chains[dref.chain_id].samples {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if !min_x.is_finite() {
        return None;
    }
    Some((
        (min_x.floor().max(0.0) as usize).min(w),
        (min_y.floor().max(0.0) as usize).min(h),
        (max_x.ceil().max(0.0) as usize).min(w),
        (max_y.ceil().max(0.0) as usize).min(h),
    ))
}

fn point_in_cycle(graph: &VectorGraph, cycle: &[DirectedChainRef], px: f64, py: f64) -> bool {
    let mut inside = false;
    for dref in cycle {
        let pts = &graph.chains[dref.chain_id].samples;
        for win in pts.windows(2) {
            let (a, b) = (win[0], win[1]);
            if (a.y > py) != (b.y > py)
                && px < (b.x - a.x) * (py - a.y) / (b.y - a.y + 1.0e-18) + a.x
            {
                inside = !inside;
            }
        }
    }
    inside
}

pub(crate) fn point_in_region(graph: &VectorGraph, region: &GraphRegion, px: f64, py: f64) -> bool {
    if !point_in_cycle(graph, &region.outer, px, py) {
        return false;
    }
    !region
        .holes
        .iter()
        .any(|hole| point_in_cycle(graph, hole, px, py))
}

pub(crate) fn project_region_extremes(
    graph: &VectorGraph,
    region: &GraphRegion,
    fill: &mut FillStyle,
) {
    match fill {
        FillStyle::LinearGradient { start, end, .. } => {
            let dx = end.x - start.x;
            let dy = end.y - start.y;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1.0e-9 {
                return;
            }
            let (ux, uy) = (dx / len, dy / len);
            let (mut t_min, mut t_max) = (0.0_f64, len);
            for dref in &region.outer {
                for p in &graph.chains[dref.chain_id].samples {
                    let t = (p.x - start.x) * ux + (p.y - start.y) * uy;
                    t_min = t_min.min(t);
                    t_max = t_max.max(t);
                }
            }
            let orig_start = *start;
            *start = Point2D::new(orig_start.x + t_min * ux, orig_start.y + t_min * uy);
            *end = Point2D::new(orig_start.x + t_max * ux, orig_start.y + t_max * uy);
        }
        FillStyle::RadialGradient { center, radius, .. } => {
            for dref in &region.outer {
                for p in &graph.chains[dref.chain_id].samples {
                    let r = ((p.x - center.x).powi(2) + (p.y - center.y).powi(2)).sqrt();
                    *radius = (*radius).max(r);
                }
            }
        }
        FillStyle::Solid(_) => {}
    }
}

pub(crate) fn passes_p95_guard(
    pts: &[(f64, f64, [f32; 3])],
    mean_lab: [f64; 3],
    fill: &FillStyle,
) -> bool {
    let mut solid_errs: Vec<f64> = pts
        .iter()
        .map(|&(_, _, lab)| {
            ((f64::from(lab[0]) - mean_lab[0]).powi(2)
                + (f64::from(lab[1]) - mean_lab[1]).powi(2)
                + (f64::from(lab[2]) - mean_lab[2]).powi(2))
            .sqrt()
        })
        .collect();
    let mut grad_errs: Vec<f64> = pts
        .iter()
        .map(|&(x, y, lab)| {
            let pred = eval_fill_oklab(fill, x, y);
            ((f64::from(lab[0]) - pred[0]).powi(2)
                + (f64::from(lab[1]) - pred[1]).powi(2)
                + (f64::from(lab[2]) - pred[2]).powi(2))
            .sqrt()
        })
        .collect();
    solid_errs.sort_by(f64::total_cmp);
    grad_errs.sort_by(f64::total_cmp);
    let idx = ((pts.len() as f64 * 0.95).floor() as usize).min(pts.len() - 1);
    grad_errs[idx] <= solid_errs[idx]
}

fn eval_fill_oklab(fill: &FillStyle, x: f64, y: f64) -> [f64; 3] {
    let (stops, t) = match fill {
        FillStyle::LinearGradient {
            start, end, stops, ..
        } => {
            let (dx, dy) = (end.x - start.x, end.y - start.y);
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq > 1.0e-12 {
                (((x - start.x) * dx + (y - start.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (stops, t)
        }
        FillStyle::RadialGradient {
            center,
            radius,
            stops,
            ..
        } => {
            let d = ((x - center.x).powi(2) + (y - center.y).powi(2)).sqrt();
            (
                stops,
                if *radius > 1.0e-9 {
                    (d / *radius).clamp(0.0, 1.0)
                } else {
                    0.0
                },
            )
        }
        FillStyle::Solid(c) => {
            let l = oklab::from_srgb(*c);
            return [f64::from(l[0]), f64::from(l[1]), f64::from(l[2])];
        }
    };
    if stops.is_empty() {
        return [0.0; 3];
    }
    let idx = stops
        .windows(2)
        .position(|w| t <= w[1].0)
        .unwrap_or_else(|| stops.len().saturating_sub(2));
    let (a, b) = if stops.len() == 1 {
        (stops[0], stops[0])
    } else {
        (stops[idx], stops[idx + 1])
    };
    let u = ((t - a.0) / (b.0 - a.0).max(1.0e-12)).clamp(0.0, 1.0);
    let la = oklab::from_srgb(a.1);
    let lb = oklab::from_srgb(b.1);
    [
        f64::from(la[0]) * (1.0 - u) + f64::from(lb[0]) * u,
        f64::from(la[1]) * (1.0 - u) + f64::from(lb[1]) * u,
        f64::from(la[2]) * (1.0 - u) + f64::from(lb[2]) * u,
    ]
}
