//! Unit tests for analytic primitive fitting (circle, ellipse, polygon, star, arc).

use std::f64::consts::{FRAC_PI_2, TAU};

use kurva_types::{
    ColorRgb, DirectedChainRef, GraphChain, GraphNode, GraphRegion, Point2D, RecognizedShape,
    VectorGraph,
};

use crate::primitives_fit::{extract_graph_primitives, fit_circle_ring, fit_open_arc};
use crate::primitives_shapes::{detect_polygon_or_star, fit_ellipse_ring};

#[test]
fn fits_circle_and_open_arc() {
    let n = 32;
    let pts: Vec<Point2D<f64>> = (0..=n)
        .map(|i| {
            let a = TAU * (i as f64) / (n as f64);
            Point2D::new(50.0 + 20.0 * a.cos(), 50.0 + 20.0 * a.sin())
        })
        .collect();
    let (cx, cy, r, err) = fit_circle_ring(&pts, 0.25).expect("circle");
    assert!((cx - 50.0).abs() < 0.05 && (cy - 50.0).abs() < 0.05 && (r - 20.0).abs() < 0.05);
    assert!(err < 0.05);

    let arc: Vec<Point2D<f64>> = (0..12)
        .map(|i| {
            let a = FRAC_PI_2 * (i as f64) / 11.0;
            Point2D::new(10.0 + 15.0 * a.cos(), 10.0 + 15.0 * a.sin())
        })
        .collect();
    let (acx, acy, ar, _, sweep, _) = fit_open_arc(&arc, 0.25).expect("open arc");
    assert!((acx - 10.0).abs() < 0.1 && (acy - 10.0).abs() < 0.1 && (ar - 15.0).abs() < 0.1);
    assert!((sweep - FRAC_PI_2).abs() < 0.1);
}

#[test]
fn fits_rotated_ellipse_polygon_and_star() {
    let rot = 0.4_f64;
    let (cr, sr) = (rot.cos(), rot.sin());
    let ell: Vec<Point2D<f64>> = (0..36)
        .map(|i| {
            let t = TAU * (i as f64) / 36.0;
            let (u, v) = (24.0 * t.cos(), 10.0 * t.sin());
            Point2D::new(40.0 + u * cr - v * sr, 40.0 + u * sr + v * cr)
        })
        .collect();
    let (cx, cy, rx, ry, _, err) = fit_ellipse_ring(&ell, 0.5).expect("ellipse");
    assert!((cx - 40.0).abs() < 0.2 && (cy - 40.0).abs() < 0.2);
    assert!((rx - 24.0).abs() < 1.0 && (ry - 10.0).abs() < 1.0 && err < 0.5);

    let star: Vec<Point2D<f64>> = (0..10)
        .map(|i| {
            let a = TAU * (i as f64) / 10.0;
            let r = if i % 2 == 0 { 20.0 } else { 9.0 };
            Point2D::new(30.0 + r * a.cos(), 30.0 + r * a.sin())
        })
        .collect();
    let (shape, _) = detect_polygon_or_star(&star, 0.25).expect("star");
    assert_eq!(shape, RecognizedShape::Star);

    let mut graph = VectorGraph {
        width: 100,
        height: 100,
        palette: vec![ColorRgb::new(0, 0, 0)],
        nodes: vec![GraphNode {
            id: 0,
            pos: star[0],
            valence: 2,
            ..Default::default()
        }],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 0,
            samples: star,
            ..Default::default()
        }],
        regions: vec![GraphRegion {
            id: 0,
            color: ColorRgb::new(0, 0, 0),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            signed_area: 500.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let detected = extract_graph_primitives(&mut graph, 0.5);
    assert_eq!(detected.len(), 1);
    assert_eq!(graph.regions[0].shape, Some(RecognizedShape::Star));
}
