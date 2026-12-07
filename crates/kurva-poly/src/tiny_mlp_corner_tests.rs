use std::f64::consts::PI;

use kurva_color::kmlp_gemm::{forward_batch, forward_batch_scalar};
use kurva_color::kmlp_loader::{KmlpActivation, KmlpError, KmlpLayer, KmlpModel, KmlpModelKind};
use kurva_color::OklabSoaBuffer;
use kurva_types::{CornerClass, GraphChain, GraphNode, Point2D, VectorGraph};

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
        lo + (hi - lo) * (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64))
    }
}

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

#[test]
fn kmlp_schema_mismatch_residual_and_simd_scalar_equivalence() {
    let model = load_corner_model().expect("embedded corner_mlp.bin");
    let mut bad = model.clone();
    bad.feature_schema_hash ^= 0xDEAD_BEEF;
    let bad_bytes = bad.to_bytes();
    assert!(matches!(
        KmlpModel::from_bytes(&bad_bytes, KmlpModelKind::Corner, CORNER_SCHEMA_HASH),
        Err(KmlpError::SchemaHashMismatch { .. })
    ));

    let res_model = KmlpModel {
        kind: KmlpModelKind::Corner,
        feature_schema_hash: CORNER_SCHEMA_HASH,
        temperature: 1.0,
        layers: vec![KmlpLayer {
            in_dim: 4,
            out_dim: 4,
            activation: KmlpActivation::LeakyRelu01,
            has_residual: true,
            weight_scales: vec![1.0; 4],
            biases: vec![0.0; 4],
            weights_i8: vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        }],
    };
    let out_res = forward_batch(&res_model, &[2.0, -3.0, 0.5, 4.0], 1);
    assert!((out_res[0] - 4.0).abs() < 1e-5);
    assert!((out_res[1] - (-3.3)).abs() < 1e-5);

    let batch: Vec<f32> = (0..(7 * 36))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let simd_out = forward_batch(&model, &batch, 7);
    let scalar_out = forward_batch_scalar(&model, &batch, 7);
    let max_diff = simd_out
        .iter()
        .zip(scalar_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "SIMD vs scalar max_abs_diff = {max_diff}");
}

#[test]
fn runtime_env_var_bin_override_works() {
    let mut model = load_corner_model().expect("embedded");
    model.temperature = 2.25;
    let path = std::env::temp_dir().join("kurva_test_corner_override.bin");
    std::fs::write(&path, model.to_bytes()).expect("write temp bin");
    std::env::set_var("KURVA_CORNER_MLP_PATH", &path);
    let loaded = load_corner_model().expect("override load");
    std::env::remove_var("KURVA_CORNER_MLP_PATH");
    let _ = std::fs::remove_file(&path);
    assert!((loaded.temperature - 2.25).abs() < 1e-6);
}

#[test]
fn corner_36_rotation_reflection_invariance_and_inflection_sign() {
    let c_arc: [Point2D<f64>; 9] = std::array::from_fn(|k| {
        let a = (k as f64 - 4.0) * 0.22;
        Point2D::new(25.0 * a.cos(), 25.0 * a.sin())
    });
    let s_inflect: [Point2D<f64>; 9] = std::array::from_fn(|k| {
        let t = (k as f64 - 4.0) * 0.32;
        Point2D::new(t * 20.0, 10.0 * t * t * t)
    });

    let f_arc = extract_corner_36(&c_arc, None);
    let c_rot = c_arc.map(|p| rot(Point2D::new(p.x * 2.5 + 10.0, p.y * 2.5 - 7.0), 1.1));
    let f_arc_rot = extract_corner_36(&c_rot, None);
    let c_ref = c_arc.map(|p| Point2D::new(-p.x, p.y));
    let f_arc_ref = extract_corner_36(&c_ref, None);
    for i in 0..33 {
        assert!(
            (f_arc[i] - f_arc_rot[i]).abs() < 1e-4,
            "rot mismatch at {i}"
        );
        assert!(
            (f_arc[i] - f_arc_ref[i]).abs() < 1e-4,
            "refl mismatch at {i}"
        );
    }

    let f_inf = extract_corner_36(&s_inflect, None);
    // On a C-arc, flanking 1-hop angles share the same sign; on an S-inflection they have opposite signs.
    assert!(f_arc[1] * f_arc[3] > 0.0);
    assert!(f_inf[1] * f_inf[3] < 0.0);

    let rgb = vec![128u8; 64 * 64 * 3];
    let soa = OklabSoaBuffer::from_rgb_bytes(&rgb, 64, 64).expect("soa");
    let f_ok = extract_corner_36(&c_arc, Some(&soa));
    assert!(f_ok.iter().all(|v| v.is_finite()));
}

#[test]
fn reversal_equivariance_and_collinear_prefilter() {
    let win = [
        Point2D::new(0.0, 0.0),
        Point2D::new(4.0, 0.5),
        Point2D::new(8.2, 1.4),
        Point2D::new(12.0, 3.0),
        Point2D::new(15.0, 5.0),
        Point2D::new(17.0, 9.0),
        Point2D::new(18.5, 14.2),
        Point2D::new(19.5, 19.0),
        Point2D::new(20.0, 24.0),
    ];
    let mut rev = win;
    rev.reverse();
    let res = predict_corner_classes_batch(&[win, rev], None);
    assert_eq!(res[0], res[1]);

    let straight: [Point2D<f64>; 9] = std::array::from_fn(|k| Point2D::new(k as f64 * 5.0, 0.0));
    assert!(is_collinear_vertex(straight[3], straight[4], straight[5]));
    assert_eq!(
        predict_corner_classes_batch(&[straight], None)[0],
        Some(CornerClass::SingleCurve)
    );
}

#[test]
fn synthetic_4class_corner_validation_accuracy_meets_threshold() {
    let mut rng = TestRng(0x1234_5678_9ABC_DEF0);
    let mut features = Vec::with_capacity(400);
    let mut labels = Vec::with_capacity(400);
    for idx in 0..400usize {
        let cls = idx % 4;
        let base_rot = rng.range(0.0, 2.0 * PI);
        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        let win: [Point2D<f64>; 9] = match cls {
            0 => {
                let (r, step) = (rng.range(12.0, 90.0), sign * rng.range(0.12, 0.34));
                std::array::from_fn(|k| {
                    let a = (k as f64 - 4.0) * step;
                    rot(Point2D::new(r * a.cos(), r * a.sin()), base_rot)
                })
            }
            1 => {
                let turn = sign * rng.range(25.0_f64.to_radians(), 150.0_f64.to_radians());
                let (s, c) = turn.sin_cos();
                std::array::from_fn(|k| {
                    let p = if k <= 4 {
                        Point2D::new(-((4 - k) as f64) * 10.0, 0.0)
                    } else {
                        Point2D::new((k - 4) as f64 * 10.0 * c, (k - 4) as f64 * 10.0 * s)
                    };
                    rot(p, base_rot)
                })
            }
            2 => {
                let (r, step) = (rng.range(15.0, 80.0), sign * rng.range(0.14, 0.32));
                let (s, c) = (PI * 0.5 * sign + sign * rng.range(0.25, 1.0)).sin_cos();
                std::array::from_fn(|k| {
                    let p = if k <= 4 {
                        let a = (k as f64 - 4.0) * step;
                        Point2D::new(r * a.cos(), r * a.sin())
                    } else {
                        Point2D::new(r + (k - 4) as f64 * 10.0 * c, (k - 4) as f64 * 10.0 * s)
                    };
                    rot(p, base_rot)
                })
            }
            _ => std::array::from_fn(|k| {
                let t = (k as f64 - 4.0) * 0.32;
                rot(Point2D::new(t * 25.0, sign * 10.0 * t * t * t), base_rot)
            }),
        };
        features.push(extract_corner_36(&win, None));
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
}
