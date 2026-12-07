//! Unit & numerical parity tests for analytical Green's Theorem Jacobian,
//! E_SI-MVC, handle arm clamping, anti-SelfX guard, and pixel-art bypass.

use kurva_types::{
    BezierSegment, ColorRgb, DirectedChainRef, GraphChain, GraphNode, GraphRegion, IndexedRaster,
    Point2D, VectorGraph,
};

use crate::bezigon_opt::fit_and_optimize_graph;
use crate::green_cov::OklabImage;
use crate::green_jacobian::pixel_coverage_and_jacobian;
use crate::joint_lm::optimize_chains_joint_lm;
use crate::simvc::{clamp_handle_ratio, segment_si_mvc_energy};
use crate::simvc_guard::{pair_self_intersects, sanitize_chain_self_intersections};

fn seg4(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> BezierSegment {
    BezierSegment {
        p0: Point2D::new(a.0, a.1),
        p1: Point2D::new(b.0, b.1),
        p2: Point2D::new(c.0, c.1),
        p3: Point2D::new(d.0, d.1),
    }
}

fn fd_jacobian_check(seg: BezierSegment, px: isize, py: isize) {
    let (_a0, j_an) = pixel_coverage_and_jacobian(&seg, px, py, 1.0);
    let eps = 1.0e-6;
    let pts = [seg.p0, seg.p1, seg.p2, seg.p3];
    for (k, &pt) in pts.iter().enumerate() {
        for axis in 0..2 {
            let (mut sp, mut sm) = (seg, seg);
            let (mut pp, mut pm) = (pt, pt);
            if axis == 0 {
                pp.x += eps;
                pm.x -= eps;
            } else {
                pp.y += eps;
                pm.y -= eps;
            }
            match k {
                0 => {
                    sp.p0 = pp;
                    sm.p0 = pm;
                }
                1 => {
                    sp.p1 = pp;
                    sm.p1 = pm;
                }
                2 => {
                    sp.p2 = pp;
                    sm.p2 = pm;
                }
                _ => {
                    sp.p3 = pp;
                    sm.p3 = pm;
                }
            }
            let fd = (pixel_coverage_and_jacobian(&sp, px, py, 1.0).0
                - pixel_coverage_and_jacobian(&sm, px, py, 1.0).0)
                / (2.0 * eps);
            assert!((fd - j_an[2 * k + axis]).abs() < 1.0e-6);
        }
    }
}

#[test]
fn analytical_green_jacobian_matches_central_fd_across_crossings() {
    fd_jacobian_check(seg4((2.3, 0.5), (2.6, 1.5), (2.4, 2.8), (2.7, 4.2)), 2, 2);
    fd_jacobian_check(seg4((1.5, 2.7), (2.3, 2.6), (2.6, 2.3), (2.7, 1.5)), 2, 2);
    let multi = seg4((0.2, 0.4), (1.8, 0.9), (2.5, 3.1), (4.4, 4.6));
    for (px, py) in [(1, 1), (2, 2), (3, 3)] {
        fd_jacobian_check(multi, px, py);
    }
}

#[test]
fn si_mvc_vanishes_on_lines_and_arcs_and_decreases_under_joint_lm() {
    let line = seg4((1.0, 2.0), (4.0, 4.0), (7.0, 6.0), (10.0, 8.0));
    assert!(segment_si_mvc_energy(&line) < 1.0e-10);

    let (r, th) = (40.0, 15.0_f64.to_radians());
    let k = (4.0 / 3.0) * (th / 4.0).tan();
    let arc = seg4(
        (r, 0.0),
        (r, k * r),
        (r * (th.cos() + k * th.sin()), r * (th.sin() - k * th.cos())),
        (r * th.cos(), r * th.sin()),
    );
    assert!(segment_si_mvc_energy(&arc) < 1.0e-9);

    let (w, h) = (24, 24);
    let indices = (0..(w * h)).map(|i| u8::from(i % w >= 12)).collect();
    let raster = IndexedRaster {
        width: w,
        height: h,
        palette: vec![ColorRgb::new(0, 0, 0), ColorRgb::new(255, 255, 255)],
        indices,
    };
    let s0 = seg4((12.0, 2.0), (10.8, 5.0), (13.2, 8.0), (12.0, 12.0));
    let s1 = seg4((12.0, 12.0), (10.8, 15.0), (13.2, 18.0), (12.0, 22.0));
    let mut graph = VectorGraph {
        width: w,
        height: h,
        palette: raster.palette.clone(),
        nodes: vec![
            GraphNode {
                id: 0,
                pos: s0.p0,
                valence: 2,
                pinned: true,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: s1.p3,
                valence: 2,
                pinned: true,
                ..Default::default()
            },
        ],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![s0.p0, s0.p3, s1.p3],
            segments: vec![s0, s1],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        }],
        regions: vec![
            GraphRegion {
                id: 0,
                color: ColorRgb::new(0, 0, 0),
                ..Default::default()
            },
            GraphRegion {
                id: 1,
                color: ColorRgb::new(255, 255, 255),
                ..Default::default()
            },
        ],
        adaptive_mvc_lambda: Some(2.0),
        estimated_qf: Some(0.5),
        ..Default::default()
    };
    let mvc_before = segment_si_mvc_energy(&s0) + segment_si_mvc_energy(&s1);
    optimize_chains_joint_lm(&mut graph, &OklabImage::from_inputs(&raster, None));
    let mvc_after = segment_si_mvc_energy(&graph.chains[0].segments[0])
        + segment_si_mvc_energy(&graph.chains[0].segments[1]);
    assert!(mvc_after < mvc_before);
}

#[test]
fn handle_clamp_anti_selfx_and_pixel_art_bypass() {
    let mut loop_seg = seg4((0.0, 0.0), (15.0, 5.0), (-5.0, 5.0), (10.0, 0.0));
    clamp_handle_ratio(&mut loop_seg);
    let chord = loop_seg.p0.distance(loop_seg.p3);
    assert!(loop_seg.p0.distance(loop_seg.p1) <= 0.85 * chord + 1.0e-9);
    assert!(loop_seg.p3.distance(loop_seg.p2) <= 0.85 * chord + 1.0e-9);

    let mut ch = GraphChain {
        segments: vec![
            loop_seg,
            seg4((10.0, 0.0), (12.0, -4.0), (-2.0, -4.0), (0.0, 0.0)),
        ],
        ..Default::default()
    };
    sanitize_chain_self_intersections(&mut ch);
    assert!(!pair_self_intersects(&ch.segments[0], &ch.segments[1]));

    let raster = IndexedRaster {
        width: 4,
        height: 4,
        palette: vec![ColorRgb::new(0, 0, 0), ColorRgb::new(255, 0, 0)],
        indices: vec![0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    };
    let pa_graph = VectorGraph {
        width: 4,
        height: 4,
        palette: raster.palette.clone(),
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(2.0, 0.0),
                valence: 2,
                is_canvas_edge: true,
                pinned: true,
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(2.0, 4.0),
                valence: 2,
                is_canvas_edge: true,
                pinned: true,
            },
        ],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![Point2D::new(2.0, 0.0), Point2D::new(2.0, 4.0)],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        }],
        regions: vec![
            GraphRegion {
                id: 0,
                color: raster.palette[0],
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                ..Default::default()
            },
            GraphRegion {
                id: 1,
                color: raster.palette[1],
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: true,
                }],
                ..Default::default()
            },
        ],
        is_pixel_art: true,
        ..Default::default()
    };
    let (opt, _) = fit_and_optimize_graph(&pa_graph, &raster, None, 0.35).expect("pixel art");
    assert_eq!(opt.chains[0].segments[0].p0, Point2D::new(2.0, 0.0));
    assert_eq!(opt.chains[0].segments[0].p3, Point2D::new(2.0, 4.0));
}
