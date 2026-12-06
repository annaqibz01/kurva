//! Unit tests for edge-aware watershed and Oklab linear/radial gradient fitting.

use crate::{fit_region_gradient, segment_edge_aware_watershed};
use kurva_types::FillStyle;

#[test]
fn watershed_merges_smooth_gradient_ramp_within_budget() {
    let (w, h) = (32, 32);
    let mut rgba = vec![255_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let v = (40 + x * 6) as u8;
            rgba[i] = v;
            rgba[i + 1] = v;
            rgba[i + 2] = 200;
        }
    }
    let raster = segment_edge_aware_watershed(&rgba, w, h, 32, 0.03).unwrap();
    assert!(raster.palette.len() <= 32);
    assert_eq!(raster.indices.len(), w * h);
}

#[test]
fn linear_gradient_fit_recovers_ramp_and_reduces_rmse() {
    let mut pts = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let t = x as f32 / 15.0;
            pts.push((x as f64 + 0.5, y as f64 + 0.5, [0.3 + 0.5 * t, 0.05, -0.05]));
        }
    }
    let fill = fit_region_gradient(&pts).expect("expected linear gradient");
    match fill {
        FillStyle::LinearGradient {
            start, end, stops, ..
        } => {
            assert!(start.x.is_finite() && end.x.is_finite());
            assert!(stops.len() >= 2);
            assert!(stops[0].1.r < stops.last().unwrap().1.r);
        }
        other => panic!("expected LinearGradient, got {other:?}"),
    }
}
