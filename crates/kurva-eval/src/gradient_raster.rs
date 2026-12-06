//! Linear-light analytical evaluation of LinearGradient and RadialGradient fills.

use crate::rasterizer::srgb_to_linear;
use kurva_types::{ColorRgb, FillStyle};

pub(crate) fn eval_fill_linear(fill: &FillStyle, fallback: ColorRgb, x: f64, y: f64) -> [f64; 3] {
    match fill {
        FillStyle::Solid(c) => [
            srgb_to_linear(c.r),
            srgb_to_linear(c.g),
            srgb_to_linear(c.b),
        ],
        FillStyle::LinearGradient {
            start, end, stops, ..
        } => {
            let dx = end.x - start.x;
            let dy = end.y - start.y;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq > 1.0e-12 {
                (((x - start.x) * dx + (y - start.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            interp_stops(stops, fallback, t)
        }
        FillStyle::RadialGradient {
            center,
            radius,
            stops,
            ..
        } => {
            let d = ((x - center.x).powi(2) + (y - center.y).powi(2)).sqrt();
            let t = if *radius > 1.0e-9 {
                (d / *radius).clamp(0.0, 1.0)
            } else {
                0.0
            };
            interp_stops(stops, fallback, t)
        }
    }
}

fn interp_stops(stops: &[(f64, ColorRgb)], fallback: ColorRgb, t: f64) -> [f64; 3] {
    if stops.is_empty() {
        return [
            srgb_to_linear(fallback.r),
            srgb_to_linear(fallback.g),
            srgb_to_linear(fallback.b),
        ];
    }
    if t <= stops[0].0 || stops.len() == 1 {
        let c = stops[0].1;
        return [
            srgb_to_linear(c.r),
            srgb_to_linear(c.g),
            srgb_to_linear(c.b),
        ];
    }
    for win in stops.windows(2) {
        if t <= win[1].0 {
            let span = (win[1].0 - win[0].0).max(1.0e-12);
            let u = ((t - win[0].0) / span).clamp(0.0, 1.0);
            let a = win[0].1;
            let b = win[1].1;
            return [
                srgb_to_linear(a.r) * (1.0 - u) + srgb_to_linear(b.r) * u,
                srgb_to_linear(a.g) * (1.0 - u) + srgb_to_linear(b.g) * u,
                srgb_to_linear(a.b) * (1.0 - u) + srgb_to_linear(b.b) * u,
            ];
        }
    }
    let c = stops[stops.len() - 1].1;
    [
        srgb_to_linear(c.r),
        srgb_to_linear(c.g),
        srgb_to_linear(c.b),
    ]
}
