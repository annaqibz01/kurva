//! Fitting-quality tests: fidelity, continuity and symmetry of the produced paths.

use super::support::{arc_point, curve_deviation, max_sample_error, point, polyline};
use crate::curve::reverse_segment;
use crate::fit_polylines;
use crate::vec2::{cross, dot, norm, sub};
use kurva_types::Point2D;

#[test]
fn exact_straight_line_fit() {
    let input = polyline(
        vec![point(0.0, 0.0), point(5.0, 0.0), point(10.0, 0.0)],
        Vec::new(),
        false,
    );
    let Ok(paths) = fit_polylines(std::slice::from_ref(&input), 0.5) else {
        panic!("straight line fitting failed");
    };
    let segments = &paths[0].segments;
    assert_eq!(segments.len(), 1);
    let segment = segments[0];
    for control in [segment.p0, segment.p1, segment.p2, segment.p3] {
        assert!(
            control.y.abs() < 1e-10,
            "span is not collinear with the chord"
        );
    }
    assert!(segment.p0.x.abs() < 1e-10);
    assert!((segment.p3.x - 10.0).abs() < 1e-10);
    assert!(max_sample_error(segments, &input.points) < 1e-10);
    assert!(curve_deviation(segments, &input.points) < 1e-10);
}

#[test]
fn sharp_corner_tangent_discontinuity() {
    let input = polyline(
        vec![point(0.0, 0.0), point(10.0, 0.0), point(10.0, 10.0)],
        vec![1],
        false,
    );
    let Ok(paths) = fit_polylines(&[input], 0.5) else {
        panic!("corner fitting failed");
    };
    let segments = &paths[0].segments;
    assert_eq!(segments.len(), 2);
    let joint = segments[0].p3;
    assert!((joint.x - 10.0).abs() < 1e-9 && joint.y.abs() < 1e-9);
    assert!((segments[1].p0.x - joint.x).abs() < 1e-12);
    assert!((segments[1].p0.y - joint.y).abs() < 1e-12);
    let incoming = sub(segments[0].p3, segments[0].p2);
    let outgoing = sub(segments[1].p1, segments[1].p0);
    let scale = norm(incoming) * norm(outgoing);
    assert!(scale > 0.0);
    assert!((cross(incoming, outgoing) / scale).abs() > 0.5);
}

#[test]
fn smooth_arc_g1_continuity() {
    // A dense sampling keeps the polyline a faithful proxy for the circle, so the
    // tolerance is below the single-span error and a split is genuinely required.
    let threshold = 0.002;
    let samples: Vec<Point2D<f64>> = (0..=64)
        .map(|step| arc_point(10.0, step as f64 * std::f64::consts::FRAC_PI_2 / 64.0))
        .collect();
    let input = polyline(samples.clone(), Vec::new(), false);
    let Ok(paths) = fit_polylines(&[input], threshold) else {
        panic!("arc fitting failed");
    };
    let segments = &paths[0].segments;
    assert!(segments.len() >= 2, "threshold should force a split");
    for pair in segments.windows(2) {
        let incoming = sub(pair[0].p3, pair[0].p2);
        let outgoing = sub(pair[1].p1, pair[1].p0);
        let first = norm(incoming);
        let second = norm(outgoing);
        assert!(first > 0.0 && second > 0.0);
        let cosine = dot(incoming, outgoing) / (first * second);
        assert!(
            (cosine - 1.0).abs() < 1e-9,
            "joint tangents are not collinear"
        );
    }
    let measured = max_sample_error(segments, &samples);
    assert!(
        measured <= threshold,
        "deviation {measured} exceeds {threshold}"
    );
}

#[test]
fn bilateral_reversal_equivariance() {
    let samples = vec![
        point(0.0, 0.0),
        point(2.0, 1.0),
        point(5.0, 1.6),
        point(8.0, 0.4),
        point(10.0, -2.0),
        point(11.5, -5.0),
    ];
    let mut mirrored = samples.clone();
    mirrored.reverse();
    let forward = polyline(samples, Vec::new(), false);
    let backward = polyline(mirrored, Vec::new(), false);
    let Ok(a) = fit_polylines(std::slice::from_ref(&forward), 0.02) else {
        panic!("forward fitting failed");
    };
    let Ok(b) = fit_polylines(std::slice::from_ref(&backward), 0.02) else {
        panic!("reversed fitting failed");
    };
    assert_eq!(a[0].segments.len(), b[0].segments.len());
    for (front, back) in a[0].segments.iter().zip(b[0].segments.iter().rev()) {
        let expected = reverse_segment(*front);
        for (left, right) in [
            (expected.p0, back.p0),
            (expected.p1, back.p1),
            (expected.p2, back.p2),
            (expected.p3, back.p3),
        ] {
            assert!((left.x - right.x).abs() < 1e-12);
            assert!((left.y - right.y).abs() < 1e-12);
        }
    }
}

#[test]
fn hausdorff_tolerance_enforced() {
    let threshold = 0.02;
    let samples: Vec<Point2D<f64>> = (0..=40)
        .map(|step| {
            let turn = step as f64 * std::f64::consts::FRAC_PI_2 / 40.0;
            arc_point(10.0 + 1.5 * (step as f64 * 0.3).sin(), turn)
        })
        .collect();
    let input = polyline(samples.clone(), Vec::new(), false);
    let Ok(paths) = fit_polylines(&[input], threshold) else {
        panic!("tolerance fitting failed");
    };
    let segments = &paths[0].segments;
    let fidelity = max_sample_error(segments, &samples);
    assert!(
        fidelity <= threshold,
        "sample deviation {fidelity} exceeds {threshold}"
    );
    let bulge = curve_deviation(segments, &samples);
    assert!(
        bulge <= threshold,
        "curve deviation {bulge} exceeds {threshold}"
    );
}

#[test]
fn closed_ring_keeps_periodic_continuity() {
    let threshold = 0.05;
    let samples: Vec<Point2D<f64>> = (0..24)
        .map(|step| arc_point(6.0, step as f64 * std::f64::consts::TAU / 24.0))
        .collect();
    let input = polyline(samples.clone(), Vec::new(), true);
    let Ok(paths) = fit_polylines(&[input], threshold) else {
        panic!("ring fitting failed");
    };
    let path = &paths[0];
    assert!(path.is_closed);
    assert!(path.segments.len() >= 4);
    let first = path.segments[0];
    let last = path.segments[path.segments.len() - 1];
    assert!(norm(sub(first.p0, last.p3)) < 1e-9);
    let incoming = sub(last.p3, last.p2);
    let outgoing = sub(first.p1, first.p0);
    let cosine = dot(incoming, outgoing) / (norm(incoming) * norm(outgoing));
    assert!((cosine - 1.0).abs() < 1e-9, "seam is not G1");
    let fidelity = max_sample_error(&path.segments, &samples);
    assert!(fidelity <= threshold, "ring deviation {fidelity}");
}

#[test]
fn rounded_rectangle_preserves_straight_sides_and_smooth_corners() {
    let mut samples = Vec::new();
    let r = 12.0;
    let corners = [
        (20.0, 20.0, std::f64::consts::PI, 1.5 * std::f64::consts::PI),
        (
            60.0,
            20.0,
            1.5 * std::f64::consts::PI,
            std::f64::consts::TAU,
        ),
        (60.0, 60.0, 0.0, 0.5 * std::f64::consts::PI),
        (20.0, 60.0, 0.5 * std::f64::consts::PI, std::f64::consts::PI),
    ];
    for (cx, cy, a0, a1) in corners {
        for s in 0..=8 {
            let t = a0 + (a1 - a0) * f64::from(s) / 8.0;
            samples.push(point(cx + r * t.cos(), cy + r * t.sin()));
        }
    }
    let input = polyline(samples.clone(), Vec::new(), true);
    let paths = fit_polylines(&[input], 0.5).expect("rounded rect should fit");
    let segs = &paths[0].segments;
    let straight_count = segs
        .iter()
        .filter(|seg| {
            let chord = sub(seg.p3, seg.p0);
            let len = norm(chord);
            if len < 10.0 {
                return false;
            }
            let d1 = norm(sub(
                seg.p1,
                Point2D::new(seg.p0.x + chord.x / 3.0, seg.p0.y + chord.y / 3.0),
            ));
            let d2 = norm(sub(
                seg.p2,
                Point2D::new(
                    seg.p0.x + 2.0 * chord.x / 3.0,
                    seg.p0.y + 2.0 * chord.y / 3.0,
                ),
            ));
            d1 < 1e-6 && d2 < 1e-6
        })
        .count();
    assert_eq!(
        straight_count, 4,
        "expected 4 exact straight sides in rounded rect: {segs:?}"
    );
    let fidelity = max_sample_error(segs, &samples);
    assert!(
        fidelity <= 0.5,
        "rounded rect error {fidelity} exceeded 0.5"
    );
}

#[test]
fn quality_report_flags_micro_sliver_colors() {
    let sliver = polyline(
        vec![
            point(2.0, 2.0),
            point(14.0, 2.0),
            point(14.0, 2.4),
            point(2.0, 2.4),
        ],
        vec![0, 1, 2, 3],
        true,
    );
    let mut big = polyline(
        vec![
            point(0.0, 0.0),
            point(40.0, 0.0),
            point(40.0, 40.0),
            point(0.0, 40.0),
        ],
        vec![0, 1, 2, 3],
        true,
    );
    big.color_id = 0;
    let mut tiny = sliver;
    tiny.color_id = 2;

    let (paths, report) =
        crate::fit_polylines_with_report(&[big, tiny], 0.5).expect("fit with report succeeds");
    assert_eq!(paths.len(), 2);
    assert_eq!(report.flagged_sliver_colors, vec![2]);
}

#[test]
fn narrow_band_raster_refinement_preserves_closure_and_nudges_smooth_knots() {
    let w = 24_usize;
    let h = 24_usize;
    let mut rgba = vec![0_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 4;
            if x >= 12 {
                rgba[base] = 255;
                rgba[base + 1] = 255;
                rgba[base + 2] = 255;
            }
            rgba[base + 3] = 255;
        }
    }
    // Left half black [0..12], set column x=11 to 75% linear white -> boundary sits slightly left of 11.5.
    for y in 4..20 {
        let base = (y * w + 11) * 4;
        rgba[base] = 225;
        rgba[base + 1] = 225;
        rgba[base + 2] = 225;
    }

    let seg = |a: (f64, f64), b: (f64, f64)| kurva_types::BezierSegment {
        p0: point(a.0, a.1),
        p1: point(a.0 + (b.0 - a.0) / 3.0, a.1 + (b.1 - a.1) / 3.0),
        p2: point(a.0 + 2.0 * (b.0 - a.0) / 3.0, a.1 + 2.0 * (b.1 - a.1) / 3.0),
        p3: point(b.0, b.1),
    };
    let mut paths = vec![kurva_types::VectorPath {
        color_id: 0,
        is_closed: true,
        segments: vec![
            seg((2.0, 4.0), (11.8, 4.0)),
            seg((11.8, 4.0), (11.8, 12.0)),
            seg((11.8, 12.0), (11.8, 20.0)),
            seg((11.8, 20.0), (2.0, 20.0)),
            seg((2.0, 20.0), (2.0, 4.0)),
        ],
    }];
    let palette = vec![
        kurva_types::ColorRgb::new(0, 0, 0),
        kurva_types::ColorRgb::new(255, 255, 255),
    ];
    crate::refine_paths_against_raster(&mut paths, &rgba, &palette, w, h, 0.35);
    let mid_knot = paths[0].segments[1].p3;
    assert!((mid_knot.x - paths[0].segments[2].p0.x).abs() < 1e-12);
    assert!(
        (mid_knot.x - 11.8).abs() <= 0.35 && mid_knot.x < 11.8,
        "expected shift toward white coverage: {mid_knot:?}"
    );
}

#[test]
fn narrow_band_raster_refinement_keeps_continuity_across_long_and_short_shared_knots() {
    let w = 80_usize;
    let h = 24_usize;
    let mut rgba = vec![0_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 4;
            if x >= 60 {
                rgba[base] = 255;
                rgba[base + 1] = 255;
                rgba[base + 2] = 255;
            }
            rgba[base + 3] = 255;
        }
    }
    for y in 4..20 {
        let base = (y * w + 59) * 4;
        rgba[base] = 225;
        rgba[base + 1] = 225;
        rgba[base + 2] = 225;
    }

    let seg = |a: (f64, f64), b: (f64, f64)| kurva_types::BezierSegment {
        p0: point(a.0, a.1),
        p1: point(a.0 + (b.0 - a.0) / 3.0, a.1 + (b.1 - a.1) / 3.0),
        p2: point(a.0 + 2.0 * (b.0 - a.0) / 3.0, a.1 + 2.0 * (b.1 - a.1) / 3.0),
        p3: point(b.0, b.1),
    };
    let mut paths = vec![
        // Path 0 has two 8px vertical spans along x=59.8 -> moves (59.8, 12.0).
        kurva_types::VectorPath {
            color_id: 0,
            is_closed: true,
            segments: vec![
                seg((2.0, 4.0), (59.8, 4.0)),
                seg((59.8, 4.0), (59.8, 12.0)),
                seg((59.8, 12.0), (59.8, 20.0)),
                seg((59.8, 20.0), (2.0, 20.0)),
                seg((2.0, 20.0), (2.0, 4.0)),
            ],
        },
        // Path 1 shares (59.8, 12.0) with one long 55px span and one 8px span.
        kurva_types::VectorPath {
            color_id: 1,
            is_closed: true,
            segments: vec![
                seg((59.8, 12.0), (75.0, 12.0)),
                seg((75.0, 12.0), (75.0, 20.0)),
                seg((75.0, 20.0), (59.8, 20.0)),
                seg((59.8, 20.0), (59.8, 12.0)),
            ],
        },
    ];
    let palette = vec![
        kurva_types::ColorRgb::new(0, 0, 0),
        kurva_types::ColorRgb::new(255, 255, 255),
    ];
    crate::refine_paths_against_raster(&mut paths, &rgba, &palette, w, h, 0.35);
    for path in &paths {
        for i in 0..path.segments.len() {
            let a = path.segments[i].p3;
            let b = path.segments[(i + 1) % path.segments.len()].p0;
            assert!(
                (a.x - b.x).abs() < 1e-12 && (a.y - b.y).abs() < 1e-12,
                "broken closure between segment {i} and next: {a:?} != {b:?}"
            );
        }
    }
}

#[test]
fn quality_report_flags_dominant_sliver_color_and_spares_solid_midtone() {
    let make_rect = |color_id: u8, x0: f64, y0: f64, w: f64, h: f64| {
        let mut p = polyline(
            vec![
                point(x0, y0),
                point(x0 + w, y0),
                point(x0 + w, y0 + h),
                point(x0, y0 + h),
            ],
            vec![0, 1, 2, 3],
            true,
        );
        p.color_id = color_id;
        p
    };

    let polylines = vec![
        // Color 0: large base region.
        make_rect(0, 0.0, 0.0, 50.0, 50.0),
        // Color 2: 3 thin slivers (area 4.8 each = 14.4) + 1 tiny 2x2 speck (area 4.0) => 75% slivers, 78% sliver area -> flagged.
        make_rect(2, 2.0, 2.0, 12.0, 0.4),
        make_rect(2, 2.0, 5.0, 12.0, 0.4),
        make_rect(2, 2.0, 8.0, 12.0, 0.4),
        make_rect(2, 2.0, 11.0, 2.0, 2.0),
        // Color 3: 3 thin slivers (area 14.4) + 1 solid 8x8 square (area 64.0) => <70% sliver area -> spared.
        make_rect(3, 20.0, 2.0, 12.0, 0.4),
        make_rect(3, 20.0, 5.0, 12.0, 0.4),
        make_rect(3, 20.0, 8.0, 12.0, 0.4),
        make_rect(3, 20.0, 12.0, 8.0, 8.0),
    ];

    let (_paths, report) =
        crate::fit_polylines_with_report(&polylines, 0.5).expect("fit with report succeeds");
    assert!(
        report.flagged_sliver_colors.contains(&2),
        "dominant sliver color 2 should be flagged: {:?}",
        report.flagged_sliver_colors
    );
    assert!(
        !report.flagged_sliver_colors.contains(&3),
        "solid-core mid-tone color 3 must not be flagged: {:?}",
        report.flagged_sliver_colors
    );
}

#[test]
fn gentle_large_radius_arc_avoids_straight_faceting() {
    // 45-degree arc of radius 450 px sampled every ~12 px (~0.026 rad/step, ~0.02 rad turns).
    // Adjacent chords must not be flattened into collinear straight segments.
    let radius = 450.0_f64;
    let samples: Vec<Point2D<f64>> = (0..=16)
        .map(|i| {
            let theta = (i as f64 / 16.0) * (std::f64::consts::PI * 0.25);
            point(radius * theta.cos(), radius * theta.sin())
        })
        .collect();
    let runs = crate::decompose::find_straight_runs(&samples, 0.75);
    assert!(
        runs.is_empty(),
        "gentle large-radius arc should not be broken into straight runs: {runs:?}"
    );
}

#[test]
fn raster_probe_samples_right_bottom_edge_centers_without_shift() {
    let (w, h) = (4usize, 4usize);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let is_edge = x == w - 1 || y == h - 1;
            rgba[i..i + 4].copy_from_slice(if is_edge {
                &[255, 255, 255, 255]
            } else {
                &[0, 0, 0, 255]
            });
        }
    }
    let (rgb_br, a_br) =
        crate::raster_probe::sample_linear_rgba(&rgba, w, h, w as f64 - 0.5, h as f64 - 0.5);
    assert!((a_br - 1.0).abs() < 1e-9);
    assert!(
        rgb_br[0] > 0.99 && rgb_br[1] > 0.99 && rgb_br[2] > 0.99,
        "got {rgb_br:?}"
    );
}

#[test]
fn small_circle_detected_while_square_polygon_rejected() {
    let small_circle = crate::circle::fit_closed_circle(
        &(0..32)
            .map(|i| {
                let a = (i as f64 / 32.0) * std::f64::consts::TAU;
                point(20.0 + 6.0 * a.cos(), 20.0 + 6.0 * a.sin())
            })
            .collect::<Vec<_>>(),
        0.5,
    )
    .expect("small circle fits");
    let circle_path = kurva_types::VectorPath {
        color_id: 0,
        segments: small_circle,
        is_closed: true,
    };
    assert!(crate::raster_probe::is_global_circle_path(&circle_path));

    let sq = [
        point(0.0, 0.0),
        point(20.0, 0.0),
        point(20.0, 20.0),
        point(0.0, 20.0),
    ];
    let sq_segs = (0..4)
        .map(|i| {
            let p0 = sq[i];
            let p3 = sq[(i + 1) % 4];
            kurva_types::BezierSegment {
                p0,
                p1: point(p0.x + (p3.x - p0.x) / 3.0, p0.y + (p3.y - p0.y) / 3.0),
                p2: point(
                    p0.x + 2.0 * (p3.x - p0.x) / 3.0,
                    p0.y + 2.0 * (p3.y - p0.y) / 3.0,
                ),
                p3,
            }
        })
        .collect();
    let sq_path = kurva_types::VectorPath {
        color_id: 0,
        segments: sq_segs,
        is_closed: true,
    };
    assert!(!crate::raster_probe::is_global_circle_path(&sq_path));
}
