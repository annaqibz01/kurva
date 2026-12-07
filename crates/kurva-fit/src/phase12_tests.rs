//! Phase 1.2 unit & geometric invariant tests: inflection splitting,
//! extrema re-anchoring, kurbo area-moment convergence, and zero-SelfX.

use kurva_types::{
    BezierSegment, ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion,
    IndexedRaster, Point2D, VectorGraph,
};

use crate::area_moment_math::{solve_area_moment_cubic, SpanMomentPrefix};
use crate::area_moment_subdiv::fit_span_area_moment;
use crate::bezigon_opt::fit_and_optimize_graph;
use crate::decompose::fit_mixed_chain_with_inflections;
use crate::extrema_anchor::reanchor_chain_extrema;
use crate::simvc_guard::{
    cubic_has_self_intersection_loop, pair_self_intersects, sanitize_chain_self_intersections,
};

fn has_interior_extremum(a: f64, b: f64, c: f64) -> bool {
    let check_t = |t: f64| t.is_finite() && t > 0.05 && t < 0.95;
    if a.abs() <= 1.0e-9 {
        return b.abs() > 1.0e-9 && check_t(-c / b);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let sd = disc.sqrt();
    check_t((-b - sd) / (2.0 * a)) || check_t((-b + sd) / (2.0 * a))
}

fn seg_is_extrema_compliant(s: &BezierSegment) -> bool {
    let ax = s.p3.x - 3.0 * s.p2.x + 3.0 * s.p1.x - s.p0.x;
    let bx = 2.0 * (s.p2.x - 2.0 * s.p1.x + s.p0.x);
    let cx = s.p1.x - s.p0.x;
    let ay = s.p3.y - 3.0 * s.p2.y + 3.0 * s.p1.y - s.p0.y;
    let by = 2.0 * (s.p2.y - 2.0 * s.p1.y + s.p0.y);
    let cy = s.p1.y - s.p0.y;
    !has_interior_extremum(ax, bx, cx) && !has_interior_extremum(ay, by, cy)
}

#[test]
fn s_curve_inflection_splits_into_monotone_curvature_cubics() {
    let pts: Vec<Point2D<f64>> = (0..=16)
        .map(|i| {
            let t = i as f64 / 16.0;
            Point2D::new(t * 40.0, 12.0 * (std::f64::consts::TAU * t).sin())
        })
        .collect();
    let segs = fit_mixed_chain_with_inflections(&pts, &[8], 0.35).expect("fit S-curve");
    assert!(
        segs.len() >= 2,
        "S-curve split at inflection must produce >= 2 cubics"
    );
    let has_knot_near_mid = segs.windows(2).any(|w| (w[0].p3.x - 20.0).abs() < 1.0e-6);
    assert!(has_knot_near_mid, "G1 knot must be preserved at x=20");
    for seg in &segs {
        let mut signs = Vec::new();
        for step in 1..8 {
            let t = step as f64 / 8.0;
            let u = 1.0 - t;
            let d1x = 3.0 * u * u * (seg.p1.x - seg.p0.x)
                + 6.0 * u * t * (seg.p2.x - seg.p1.x)
                + 3.0 * t * t * (seg.p3.x - seg.p2.x);
            let d1y = 3.0 * u * u * (seg.p1.y - seg.p0.y)
                + 6.0 * u * t * (seg.p2.y - seg.p1.y)
                + 3.0 * t * t * (seg.p3.y - seg.p2.y);
            let d2x = 6.0 * u * (seg.p2.x - 2.0 * seg.p1.x + seg.p0.x)
                + 6.0 * t * (seg.p3.x - 2.0 * seg.p2.x + seg.p1.x);
            let d2y = 6.0 * u * (seg.p2.y - 2.0 * seg.p1.y + seg.p0.y)
                + 6.0 * t * (seg.p3.y - 2.0 * seg.p2.y + seg.p1.y);
            let cross = d1x * d2y - d1y * d2x;
            if cross.abs() > 1.0e-3 {
                signs.push(cross > 0.0);
            }
        }
        if let Some(&first) = signs.first() {
            assert!(
                signs.iter().all(|&s| s == first),
                "each split cubic should keep single-sign curvature"
            );
        }
    }
}

#[test]
fn extrema_reanchor_splits_rotated_ellipse_and_skips_micro_serif() {
    let mut ch = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 1,
        samples: vec![Point2D::new(0.0, 0.0), Point2D::new(20.0, 0.0)],
        segments: vec![BezierSegment {
            p0: Point2D::new(0.0, 0.0),
            p1: Point2D::new(5.0, 18.0),
            p2: Point2D::new(15.0, 18.0),
            p3: Point2D::new(20.0, 0.0),
        }],
        ..Default::default()
    };
    reanchor_chain_extrema(&mut ch);
    assert_eq!(ch.segments.len(), 2, "arch should split at 12 o'clock");
    assert!(ch.segments.iter().all(seg_is_extrema_compliant));
    assert!((ch.segments[0].p2.y - ch.segments[0].p3.y).abs() < 1.0e-9);
    assert!((ch.segments[1].p1.y - ch.segments[1].p0.y).abs() < 1.0e-9);

    // Micro-serif (< 1.75 px chord) must NOT be split.
    let mut micro = GraphChain {
        id: 1,
        start_node: 0,
        end_node: 1,
        samples: vec![Point2D::new(0.0, 0.0), Point2D::new(2.0, 0.0)],
        segments: vec![BezierSegment {
            p0: Point2D::new(0.0, 0.0),
            p1: Point2D::new(0.5, 1.5),
            p2: Point2D::new(1.5, 1.5),
            p3: Point2D::new(2.0, 0.0),
        }],
        ..Default::default()
    };
    reanchor_chain_extrema(&mut micro);
    assert_eq!(micro.segments.len(), 1, "micro-serif < 1.75 px must skip");
}

#[test]
fn kurbo_area_moment_quartic_convergence_and_compactness() {
    let r = 40.0;
    let pts: Vec<Point2D<f64>> = (0..=24)
        .map(|i| {
            let a = std::f64::consts::FRAC_PI_2 * (i as f64 / 24.0);
            Point2D::new(r * a.cos(), r * a.sin())
        })
        .collect();
    let prefix = SpanMomentPrefix::new(&pts);
    let (area, mx) = prefix.local_area_and_x_moment(0, pts.len() - 1);
    let t0 = Point2D::new(0.0, 1.0);
    let t1 = Point2D::new(-1.0, 0.0);
    let (seg, ratio) = solve_area_moment_cubic(pts[0], pts[pts.len() - 1], t0, t1, area, mx);
    assert!(ratio <= 0.85, "quarter circle arm ratio must stay <= 0.85");
    let mid = seg.sample(0.5);
    let radial_err = (mid.x.hypot(mid.y) - r).abs();
    assert!(radial_err < 0.05, "radial error too high: {radial_err}");

    let fitted = fit_span_area_moment(&pts, Some(t0), Some(t1), 0.25);
    assert_eq!(fitted.len(), 1, "quarter circle fits in 1 cubic");
}

#[test]
fn zero_selfx_on_loop_and_pixel_art_untouched() {
    let looping = BezierSegment {
        p0: Point2D::new(0.0, 0.0),
        p1: Point2D::new(25.0, 10.0),
        p2: Point2D::new(-5.0, 10.0),
        p3: Point2D::new(20.0, 0.0),
    };
    assert!(cubic_has_self_intersection_loop(&looping));
    assert!(pair_self_intersects(&looping, &looping));

    let mut ch = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 0,
        samples: vec![Point2D::new(0.0, 0.0), Point2D::new(20.0, 0.0)],
        segments: vec![looping],
        ..Default::default()
    };
    sanitize_chain_self_intersections(&mut ch);
    assert!(!cubic_has_self_intersection_loop(&ch.segments[0]));

    let pa_graph = VectorGraph {
        width: 4,
        height: 4,
        palette: vec![ColorRgb::new(0, 0, 0), ColorRgb::new(255, 255, 255)],
        nodes: vec![GraphNode {
            id: 0,
            pos: Point2D::new(1.0, 1.0),
            valence: 2,
            ..Default::default()
        }],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 0,
            samples: vec![
                Point2D::new(1.0, 1.0),
                Point2D::new(3.0, 1.0),
                Point2D::new(3.0, 3.0),
                Point2D::new(1.0, 3.0),
                Point2D::new(1.0, 1.0),
            ],
            is_corner_start: true,
            is_corner_end: true,
            ..Default::default()
        }],
        regions: vec![GraphRegion {
            id: 0,
            color: ColorRgb::new(255, 255, 255),
            fill: FillStyle::Solid(ColorRgb::new(255, 255, 255)),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            ..Default::default()
        }],
        is_pixel_art: true,
        ..Default::default()
    };
    let raster = IndexedRaster {
        width: 4,
        height: 4,
        palette: pa_graph.palette.clone(),
        indices: vec![0; 16],
    };
    let (opt, rep) = fit_and_optimize_graph(&pa_graph, &raster, None, 0.35).expect("pixel art");
    assert!(opt.is_pixel_art);
    assert_eq!(rep.vis_rmse, 0.0);
}
