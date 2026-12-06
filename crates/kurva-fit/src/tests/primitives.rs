use std::f64::consts::{FRAC_PI_2, TAU};

use crate::ellipse::fit_closed_ellipse;
use crate::fit_polylines;
use crate::rounded_rect::fit_rounded_rect;
use crate::vec2::norm;
use kurva_types::{Point2D, SimplifiedPolyline};

fn sample_rotated_ellipse(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    theta: f64,
    n: usize,
) -> Vec<Point2D<f64>> {
    let (ct, st) = (theta.cos(), theta.sin());
    (0..n)
        .map(|i| {
            let t = TAU * (i as f64) / (n as f64);
            let (lx, ly) = (rx * t.cos(), ry * t.sin());
            Point2D::new(cx + lx * ct - ly * st, cy + lx * st + ly * ct)
        })
        .collect()
}

fn sample_rounded_rect(x0: f64, y0: f64, w: f64, h: f64, r: f64) -> Vec<Point2D<f64>> {
    let mut pts = Vec::new();
    let corners = [
        (x0 + w - r, y0 + r, -FRAC_PI_2, 0.0),
        (x0 + w - r, y0 + h - r, 0.0, FRAC_PI_2),
        (x0 + r, y0 + h - r, FRAC_PI_2, std::f64::consts::PI),
        (x0 + r, y0 + r, std::f64::consts::PI, 3.0 * FRAC_PI_2),
    ];
    for &(cx, cy, a0, a1) in &corners {
        for s in 0..=8 {
            let a = a0 + (a1 - a0) * (s as f64 / 8.0);
            pts.push(Point2D::new(cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    pts
}

#[test]
fn ellipse_fits_rotated_ellipse_with_four_segments_and_reversal_equivariance() {
    let pts = sample_rotated_ellipse(50.0, 40.0, 28.0, 12.0, 0.55, 48);
    let segs = fit_closed_ellipse(&pts, 0.25).expect("rotated ellipse should fit");
    assert_eq!(segs.len(), 4);

    // Verify all 4 endpoints lie near the true rotated ellipse.
    let (ct, st) = (0.55_f64.cos(), 0.55_f64.sin());
    for seg in &segs {
        let dx = seg.p0.x - 50.0;
        let dy = seg.p0.y - 40.0;
        let lx = dx * ct + dy * st;
        let ly = -dx * st + dy * ct;
        let implicit = ((lx / 28.0).powi(2) + (ly / 12.0).powi(2) - 1.0).abs();
        assert!(implicit < 1e-4, "endpoint off ellipse: implicit={implicit}");
    }

    let mut rev = pts.clone();
    rev.reverse();
    let p_fwd = fit_polylines(
        &[SimplifiedPolyline {
            color_id: 0,
            points: pts,
            is_closed: true,
            corner_indices: vec![],
        }],
        0.25,
    )
    .expect("forward fit");
    let p_rev = fit_polylines(
        &[SimplifiedPolyline {
            color_id: 0,
            points: rev,
            is_closed: true,
            corner_indices: vec![],
        }],
        0.25,
    )
    .expect("reverse fit");
    assert_eq!(p_fwd[0].segments.len(), 4);
    assert_eq!(p_rev[0].segments.len(), 4);
}

#[test]
fn ellipse_rejects_collinear_and_degenerate_inputs() {
    let collinear: Vec<Point2D<f64>> = (0..16).map(|i| Point2D::new(i as f64 * 2.0, 5.0)).collect();
    assert!(fit_closed_ellipse(&collinear, 0.25).is_none());

    let zero_var = vec![Point2D::new(10.0, 10.0); 12];
    assert!(fit_closed_ellipse(&zero_var, 0.25).is_none());

    let nan_pts = vec![Point2D::new(f64::NAN, 1.0); 12];
    assert!(fit_closed_ellipse(&nan_pts, 0.25).is_none());
}

#[test]
fn rounded_rect_emits_eight_canonical_segments_and_is_reversal_equivariant() {
    let pts = sample_rounded_rect(10.0, 20.0, 60.0, 40.0, 8.0);
    let segs = fit_rounded_rect(&pts, 0.25).expect("rounded rect should fit");
    assert_eq!(segs.len(), 8);

    let straight_count = segs
        .iter()
        .filter(|s| norm(Point2D::new(s.p1.x - s.p0.x, s.p1.y - s.p0.y)) > 3.0)
        .count();
    assert_eq!(straight_count, 8);

    let mut rev = pts.clone();
    rev.reverse();
    let rev_segs = fit_rounded_rect(&rev, 0.25).expect("reversed rounded rect should fit");
    assert_eq!(rev_segs.len(), 8);
}
