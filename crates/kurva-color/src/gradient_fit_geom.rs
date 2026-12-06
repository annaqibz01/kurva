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
