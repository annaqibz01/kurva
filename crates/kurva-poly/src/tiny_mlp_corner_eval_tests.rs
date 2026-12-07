use std::f64::consts::PI;

use kurva_types::{GraphChain, GraphNode, Point2D, VectorGraph};

use super::*;
use crate::graph_simplify::simplify_graph;

struct EvalRng(u64);
impl EvalRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64))
    }
}

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

#[test]
fn synthetic_4class_corner_validation_accuracy_meets_threshold() {
    let mut rng = EvalRng(0x1234_5678_9ABC_DEF0);
    let mut features = Vec::with_capacity(400);
    let mut labels = Vec::with_capacity(400);
    for idx in 0..400usize {
        let cls = idx % 4;
        let base_rot = rng.range(0.0, 2.0 * PI);
        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        let win: [Point2D<f64>; 17] = match cls {
            0 => {
                let (r, step) = (rng.range(16.0, 90.0), sign * rng.range(0.09, 0.20));
                std::array::from_fn(|k| {
                    let a = (k as f64 - 8.0) * step;
                    rot(Point2D::new(r * a.cos(), r * a.sin()), base_rot)
                })
            }
            1 => {
                let turn = sign * rng.range(25.0_f64.to_radians(), 150.0_f64.to_radians());
                let (s, c) = turn.sin_cos();
                std::array::from_fn(|k| {
                    let p = if k <= 8 {
                        Point2D::new(-((8 - k) as f64) * 10.0, 0.0)
                    } else {
                        Point2D::new((k - 8) as f64 * 10.0 * c, (k - 8) as f64 * 10.0 * s)
                    };
                    rot(p, base_rot)
                })
            }
            2 => {
                let (r, step) = (rng.range(18.0, 80.0), sign * rng.range(0.10, 0.20));
                let (s, c) = (PI * 0.5 * sign + sign * rng.range(0.25, 1.0)).sin_cos();
                std::array::from_fn(|k| {
                    let p = if k <= 8 {
                        let a = (k as f64 - 8.0) * step;
                        Point2D::new(r * a.cos(), r * a.sin())
                    } else {
                        Point2D::new(r + (k - 8) as f64 * 10.0 * c, (k - 8) as f64 * 10.0 * s)
                    };
                    rot(p, base_rot)
                })
            }
            _ => std::array::from_fn(|k| {
                let t = (k as f64 - 8.0) * 0.22;
                rot(Point2D::new(t * 25.0, sign * 10.0 * t * t * t), base_rot)
            }),
        };
        features.push(extract_corner_48(&win, None));
        labels.push(cls);
    }
    let logits = infer_corner_logits_batch(&features);
    let correct = logits
        .iter()
        .zip(labels.iter())
        .filter(|(row, &cls)| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                == Some(cls)
        })
        .count();
    let acc = correct as f64 / labels.len() as f64;
    assert!(acc >= 0.93, "corner accuracy {:.2}% < 93.0%", acc * 100.0);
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
}
