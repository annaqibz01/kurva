use crate::fit_polylines;
use crate::refine::fit_arc;
use crate::vec2::{cross, norm, sub};
use kurva_types::{BezierSegment, Point2D, SimplifiedPolyline};

fn eval_cubic(s: &BezierSegment, t: f64) -> Point2D<f64> {
    let u = 1.0 - t;
    let b0 = u * u * u;
    let b1 = 3.0 * u * u * t;
    let b2 = 3.0 * u * t * t;
    let b3 = t * t * t;
    Point2D {
        x: b0 * s.p0.x + b1 * s.p1.x + b2 * s.p2.x + b3 * s.p3.x,
        y: b0 * s.p0.y + b1 * s.p1.y + b2 * s.p2.y + b3 * s.p3.y,
    }
}

#[test]
fn asymmetric_g1_recovers_skewed_handles_and_preserves_collinearity() {
    let seg_a = BezierSegment {
        p0: Point2D { x: 0.0, y: 0.0 },
        p1: Point2D { x: 2.0, y: 6.0 },
        p2: Point2D { x: 10.0, y: 12.0 },
        p3: Point2D { x: 14.0, y: 12.0 },
    };
    let seg_b = BezierSegment {
        p0: Point2D { x: 14.0, y: 12.0 },
        p1: Point2D { x: 24.0, y: 12.0 },
        p2: Point2D { x: 36.0, y: 5.0 },
        p3: Point2D { x: 40.0, y: 0.0 },
    };

    let mut samples = Vec::new();
    for i in 0..=20 {
        samples.push(eval_cubic(&seg_a, i as f64 / 20.0));
    }
    for i in 1..=20 {
        samples.push(eval_cubic(&seg_b, i as f64 / 20.0));
    }

    let fitted = fit_arc(&samples, 0.25, false).expect("fit_arc should succeed");
    assert!(
        fitted.len() <= 3,
        "expected compact asymmetric G1 fit, got {} spans",
        fitted.len()
    );

    for pair in fitted.windows(2) {
        let h_in = sub(pair[0].p3, pair[0].p2);
        let h_out = sub(pair[1].p1, pair[1].p0);
        let len_in = norm(h_in);
        let len_out = norm(h_out);
        assert!(len_in > 0.0 && len_out > 0.0);
        let cross_norm = cross(h_in, h_out).abs() / (len_in * len_out);
        assert!(
            cross_norm < 1e-9,
            "interior G1 collinearity violated: sin={cross_norm}"
        );
    }
}

#[test]
fn asymmetric_g1_reversal_equivariance() {
    let seg = BezierSegment {
        p0: Point2D { x: 0.0, y: 0.0 },
        p1: Point2D { x: 1.5, y: 8.0 },
        p2: Point2D { x: 12.0, y: 10.0 },
        p3: Point2D { x: 20.0, y: 2.0 },
    };
    let points: Vec<Point2D<f64>> = (0..=24)
        .map(|i| eval_cubic(&seg, i as f64 / 24.0))
        .collect();
    let mut rev_points = points.clone();
    rev_points.reverse();

    let fwd = fit_polylines(
        &[SimplifiedPolyline {
            color_id: 0,
            points,
            is_closed: false,
            corner_indices: vec![],
        }],
        0.15,
    )
    .expect("forward fit");
    let bwd = fit_polylines(
        &[SimplifiedPolyline {
            color_id: 0,
            points: rev_points,
            is_closed: false,
            corner_indices: vec![],
        }],
        0.15,
    )
    .expect("reverse fit");

    let s_fwd = &fwd[0].segments;
    let s_bwd = &bwd[0].segments;
    assert_eq!(s_fwd.len(), s_bwd.len());
    for (a, b) in s_fwd.iter().zip(s_bwd.iter().rev()) {
        assert!((a.p0.x - b.p3.x).abs() < 1e-12 && (a.p0.y - b.p3.y).abs() < 1e-12);
        assert!((a.p1.x - b.p2.x).abs() < 1e-12 && (a.p1.y - b.p2.y).abs() < 1e-12);
        assert!((a.p2.x - b.p1.x).abs() < 1e-12 && (a.p2.y - b.p1.y).abs() < 1e-12);
        assert!((a.p3.x - b.p0.x).abs() < 1e-12 && (a.p3.y - b.p0.y).abs() < 1e-12);
    }
}
