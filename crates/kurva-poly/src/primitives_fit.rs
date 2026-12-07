//! Analytic primitive detection (circles, ellipses, polygons, stars, arcs).

use std::f64::consts::TAU;

use kurva_types::{CurvePrimitive, Point2D, RecognizedShape, VectorGraph};

use crate::primitives_shapes::{
    detect_polygon_or_star, fit_ellipse_ring, kasa_circle, strip_closing,
};

#[derive(Debug, Clone, PartialEq)]
pub enum PrimitiveKind {
    Circle {
        center: Point2D<f64>,
        radius: f64,
    },
    Ellipse {
        center: Point2D<f64>,
        rx: f64,
        ry: f64,
        rotation: f64,
    },
    Polygon {
        center: Point2D<f64>,
        radius: f64,
        sides: usize,
    },
    Star {
        center: Point2D<f64>,
        outer_r: f64,
        inner_r: f64,
        points: usize,
    },
    Arc {
        center: Point2D<f64>,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct DetectedPrimitive {
    pub chain_id: usize,
    pub kind: PrimitiveKind,
    pub max_error: f64,
}

/// Detect analytic primitives across all non-pixel-art chains in `graph`.
pub fn extract_graph_primitives(graph: &mut VectorGraph, tol: f64) -> Vec<DetectedPrimitive> {
    if graph.is_pixel_art || !tol.is_finite() || tol <= 0.0 {
        return Vec::new();
    }
    let mut detected = Vec::new();
    let mut chain_shapes: Vec<Option<RecognizedShape>> = vec![None; graph.chains.len()];

    for (idx, chain) in graph.chains.iter_mut().enumerate() {
        let is_closed = chain.start_node == chain.end_node && chain.samples.len() >= 4;
        if is_closed {
            if let Some((cx, cy, r, err)) = fit_circle_ring(&chain.samples, tol) {
                chain.primitives = vec![CurvePrimitive::CircularArc {
                    center: Point2D::new(cx, cy),
                    radius: r,
                    start_angle: 0.0,
                    sweep_angle: TAU,
                }];
                chain_shapes[idx] = Some(RecognizedShape::Circle);
                detected.push(DetectedPrimitive {
                    chain_id: chain.id,
                    kind: PrimitiveKind::Circle {
                        center: Point2D::new(cx, cy),
                        radius: r,
                    },
                    max_error: err,
                });
                continue;
            }
            if let Some((cx, cy, rx, ry, rot, err)) = fit_ellipse_ring(&chain.samples, tol) {
                chain.primitives = vec![CurvePrimitive::EllipticalArc {
                    center: Point2D::new(cx, cy),
                    rx,
                    ry,
                    rotation: rot,
                    start_angle: 0.0,
                    sweep_angle: TAU,
                }];
                chain_shapes[idx] = Some(RecognizedShape::Ellipse);
                detected.push(DetectedPrimitive {
                    chain_id: chain.id,
                    kind: PrimitiveKind::Ellipse {
                        center: Point2D::new(cx, cy),
                        rx,
                        ry,
                        rotation: rot,
                    },
                    max_error: err,
                });
                continue;
            }
            if let Some((shape, prim)) = detect_polygon_or_star(&chain.samples, tol) {
                chain_shapes[idx] = Some(shape);
                detected.push(DetectedPrimitive {
                    chain_id: chain.id,
                    kind: prim,
                    max_error: tol * 0.5,
                });
            }
        } else if chain.samples.len() >= 5 {
            if let Some((cx, cy, r, start_a, sweep_a, err)) = fit_open_arc(&chain.samples, tol) {
                chain.primitives = vec![CurvePrimitive::CircularArc {
                    center: Point2D::new(cx, cy),
                    radius: r,
                    start_angle: start_a,
                    sweep_angle: sweep_a,
                }];
                detected.push(DetectedPrimitive {
                    chain_id: chain.id,
                    kind: PrimitiveKind::Arc {
                        center: Point2D::new(cx, cy),
                        radius: r,
                        start_angle: start_a,
                        sweep_angle: sweep_a,
                    },
                    max_error: err,
                });
            }
        }
    }

    for region in &mut graph.regions {
        if region.outer.len() == 1 && region.shape.is_none() {
            if let Some(pos) = graph
                .chains
                .iter()
                .position(|c| c.id == region.outer[0].chain_id)
            {
                region.shape = chain_shapes[pos];
            }
        }
    }
    detected
}

pub fn fit_circle_ring(pts: &[Point2D<f64>], tol: f64) -> Option<(f64, f64, f64, f64)> {
    let distinct = strip_closing(pts);
    if distinct.len() < 6 {
        return None;
    }
    let (cx, cy, r, max_dev) = kasa_circle(distinct)?;
    (r >= 2.0 && max_dev <= tol).then_some((cx, cy, r, max_dev))
}

pub fn fit_open_arc(pts: &[Point2D<f64>], tol: f64) -> Option<(f64, f64, f64, f64, f64, f64)> {
    if pts.len() < 5 {
        return None;
    }
    let (cx, cy, r, max_dev) = kasa_circle(pts)?;
    if r < 2.5 || r > 4096.0 || max_dev > tol * 0.75 {
        return None;
    }
    let a0 = (pts[0].y - cy).atan2(pts[0].x - cx);
    let mut sweep = 0.0_f64;
    let mut prev = a0;
    for p in &pts[1..] {
        let cur = (p.y - cy).atan2(p.x - cx);
        let mut da = cur - prev;
        while da > std::f64::consts::PI {
            da -= TAU;
        }
        while da < -std::f64::consts::PI {
            da += TAU;
        }
        sweep += da;
        prev = cur;
    }
    if sweep.abs() < 0.25 || sweep.abs() > TAU - 0.08 {
        return None;
    }
    Some((cx, cy, r, a0, sweep, max_dev))
}
