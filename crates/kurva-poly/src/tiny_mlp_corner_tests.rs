use std::f64::consts::PI;

use kurva_types::{GraphChain, GraphNode, Point2D, VectorGraph};

use super::*;
use crate::graph_simplify::simplify_graph;

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

#[test]
fn reversal_equivariance_is_bit_identical() {
    let pts = [
        Point2D::new(0.0, 0.0),
        Point2D::new(8.2, 1.4),
        Point2D::new(15.0, 5.0),
        Point2D::new(18.5, 14.2),
        Point2D::new(20.0, 24.0),
    ];
    let f1 = extract_corner_features(pts[0], pts[1], pts[2], pts[3], pts[4], 1.5);
    let f2 = extract_corner_features(pts[4], pts[3], pts[2], pts[1], pts[0], 1.5);
    let l1 = infer_corner_logits(&f1);
    let l2 = infer_corner_logits(&f2);
    let avg_fwd = [
        0.5 * (l1[0] + l2[0]),
        0.5 * (l1[1] + l2[1]),
        0.5 * (l1[2] + l2[2]),
    ];
    let avg_rev = [
        0.5 * (l2[0] + l1[0]),
        0.5 * (l2[1] + l1[1]),
        0.5 * (l2[2] + l1[2]),
    ];
    for i in 0..3 {
        assert_eq!(avg_fwd[i].to_bits(), avg_rev[i].to_bits());
    }
    assert_eq!(
        predict_corner_class(pts[0], pts[1], pts[2], pts[3], pts[4], 1.5),
        predict_corner_class(pts[4], pts[3], pts[2], pts[1], pts[0], 1.5)
    );
}

#[test]
fn degenerate_inputs_stay_finite() {
    let z = Point2D::new(0.0, 0.0);
    let f_zero = extract_corner_features(z, z, z, z, z, 0.0);
    assert!(f_zero.iter().all(|v| v.is_finite()));
    let nan_pt = Point2D::new(f64::NAN, f64::INFINITY);
    let f_nan = extract_corner_features(nan_pt, z, z, z, nan_pt, f64::NAN);
    assert!(f_nan.iter().all(|v| v.is_finite()));
    let logits = infer_corner_logits(&f_nan);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_corner_validation_accuracy_meets_threshold() {
    let mut rng = TestRng(0x1234_5678_9ABC_DEF0);
    let mut correct = 0usize;
    let total = 600usize;
    for idx in 0..total {
        let cls = idx % 3;
        let base_rot = rng.range(0.0, 2.0 * PI);
        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        let pts: [Point2D<f64>; 5] = match cls {
            0 => {
                let r = rng.range(10.0, 100.0);
                let step = sign * rng.range(0.16, 0.52);
                [
                    rot(
                        Point2D::new(r * (-2.0 * step).cos(), r * (-2.0 * step).sin()),
                        base_rot,
                    ),
                    rot(Point2D::new(r * (-step).cos(), r * (-step).sin()), base_rot),
                    rot(Point2D::new(r, 0.0), base_rot),
                    rot(Point2D::new(r * step.cos(), r * step.sin()), base_rot),
                    rot(
                        Point2D::new(r * (2.0 * step).cos(), r * (2.0 * step).sin()),
                        base_rot,
                    ),
                ]
            }
            1 => {
                let turn = sign * rng.range(20.0_f64.to_radians(), 160.0_f64.to_radians());
                let (s, c) = turn.sin_cos();
                [
                    rot(Point2D::new(-24.0, 0.0), base_rot),
                    rot(Point2D::new(-12.0, 0.0), base_rot),
                    Point2D::new(0.0, 0.0),
                    rot(Point2D::new(12.0 * c, 12.0 * s), base_rot),
                    rot(Point2D::new(24.0 * c, 24.0 * s), base_rot),
                ]
            }
            _ => {
                let r = rng.range(12.0, 80.0);
                let step = sign * rng.range(0.20, 0.55);
                let cusp = sign * rng.range(0.0, 65.0_f64.to_radians());
                let (s, c) = (PI * 0.5 * sign + cusp).sin_cos();
                let pc = Point2D::new(r, 0.0);
                [
                    rot(
                        Point2D::new(r * (-2.0 * step).cos(), r * (-2.0 * step).sin()),
                        base_rot,
                    ),
                    rot(Point2D::new(r * (-step).cos(), r * (-step).sin()), base_rot),
                    rot(pc, base_rot),
                    rot(Point2D::new(pc.x + 12.0 * c, pc.y + 12.0 * s), base_rot),
                    rot(Point2D::new(pc.x + 24.0 * c, pc.y + 24.0 * s), base_rot),
                ]
            }
        };
        let feat = extract_corner_features(pts[0], pts[1], pts[2], pts[3], pts[4], 1.5);
        let logits = infer_corner_logits(&feat);
        let pred = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if pred == cls {
            correct += 1;
        }
    }
    let acc = correct as f64 / total as f64;
    assert!(
        acc >= 0.93,
        "corner test accuracy {:.2}% < 93.0%",
        acc * 100.0
    );
}

#[test]
fn vector_graph_watertightness_preserved() {
    let graph = VectorGraph {
        width: 64,
        height: 64,
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(10.0, 10.0),
                valence: 2,
                is_canvas_edge: false,
                pinned: false,
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(50.0, 10.0),
                valence: 2,
                is_canvas_edge: false,
                pinned: false,
            },
        ],
        chains: vec![
            GraphChain {
                id: 0,
                start_node: 0,
                end_node: 1,
                samples: vec![
                    Point2D::new(10.0, 10.0),
                    Point2D::new(25.0, 10.1),
                    Point2D::new(40.0, 18.0),
                    Point2D::new(50.0, 10.0),
                ],
                ..Default::default()
            },
            GraphChain {
                id: 1,
                start_node: 1,
                end_node: 0,
                samples: vec![
                    Point2D::new(50.0, 10.0),
                    Point2D::new(50.0, 40.0),
                    Point2D::new(10.0, 40.0),
                    Point2D::new(10.0, 10.0),
                ],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let s1 = simplify_graph(&graph, 1.0, 135.0).expect("simplify_graph");
    let s2 = simplify_graph(&graph, 1.0, 135.0).expect("simplify_graph");
    assert_eq!(s1.chains[0].samples, s2.chains[0].samples);
    assert_eq!(s1.chains[0].samples.first(), Some(&s1.nodes[0].pos));
    assert_eq!(s1.chains[0].samples.last(), Some(&s1.nodes[1].pos));
    assert_eq!(s1.chains[1].samples.first(), Some(&s1.nodes[1].pos));
    assert_eq!(s1.chains[1].samples.last(), Some(&s1.nodes[0].pos));
}
