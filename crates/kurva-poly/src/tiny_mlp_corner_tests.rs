use std::f64::consts::PI;

use kurva_color::kmlp_gemm::{forward_batch, forward_batch_scalar};
use kurva_color::kmlp_loader::{KmlpActivation, KmlpError, KmlpLayer, KmlpModel, KmlpModelKind};
use kurva_color::OklabSoaBuffer;
use kurva_types::{CornerClass, Point2D};

use super::*;

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

#[test]
fn kmlp_schema_residual_topology_and_simd_equivalence() {
    let model = load_corner_model().expect("embedded corner_mlp.bin");
    let dims: Vec<(usize, usize, bool)> = model
        .layers
        .iter()
        .map(|l| (l.in_dim, l.out_dim, l.has_residual))
        .collect();
    assert_eq!(
        dims,
        vec![
            (48, 320, false),
            (320, 320, false),
            (320, 320, true),
            (320, 96, false),
            (96, 4, false),
        ]
    );

    let mut bad = model.clone();
    bad.feature_schema_hash ^= 0xDEAD_BEEF;
    assert!(matches!(
        KmlpModel::from_bytes(&bad.to_bytes(), KmlpModelKind::Corner, CORNER_SCHEMA_HASH),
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

    let batch: Vec<f32> = (0..(7 * 48))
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
fn corner_48_invariance_wrapping_chamfer_and_oklab() {
    let hex: Vec<Point2D<f64>> = (0..6)
        .map(|k| rot(Point2D::new(20.0, 0.0), k as f64 * PI / 3.0))
        .collect();
    let closed_win = build_window_from_chain(&hex, 1, true);
    assert_eq!(closed_win[0], hex[5]);
    assert_eq!(closed_win[8], hex[1]);
    assert_eq!(closed_win[16], hex[3]);
    let open_win = build_window_from_chain(&hex, 1, false);
    assert_eq!(open_win[0], hex[0]);
    assert_eq!(open_win[16], hex[5]);

    let c_arc: [Point2D<f64>; 17] = std::array::from_fn(|k| {
        let a = (k as f64 - 8.0) * 0.14;
        Point2D::new(25.0 * a.cos(), 25.0 * a.sin())
    });
    let s_inflect: [Point2D<f64>; 17] = std::array::from_fn(|k| {
        let t = (k as f64 - 8.0) * 0.22;
        Point2D::new(t * 20.0, 10.0 * t * t * t)
    });

    let f_arc = extract_corner_48(&c_arc, None);
    let c_rot = c_arc.map(|p| rot(Point2D::new(p.x * 2.5 + 10.0, p.y * 2.5 - 7.0), 1.1));
    let f_arc_rot = extract_corner_48(&c_rot, None);
    let c_ref = c_arc.map(|p| Point2D::new(-p.x, p.y));
    let f_arc_ref = extract_corner_48(&c_ref, None);
    for i in 0..45 {
        assert!((f_arc[i] - f_arc_rot[i]).abs() < 1e-4, "rot mismatch {i}");
        assert!((f_arc[i] - f_arc_ref[i]).abs() < 1e-4, "refl mismatch {i}");
    }

    let f_inf = extract_corner_48(&s_inflect, None);
    assert!(f_arc[6] * f_arc[8] > 0.0);
    assert!(f_inf[6] * f_inf[8] < 0.0);
    assert!(f_arc[44] >= 0.0 && f_arc[44] <= 4.0);

    let straight: [Point2D<f64>; 17] = std::array::from_fn(|k| Point2D::new(k as f64 * 4.0, 0.0));
    assert_eq!(extract_corner_48(&straight, None)[44], 0.0);

    let mut rgb = vec![20u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 32..64 {
            let idx = (y * 64 + x) * 3;
            rgb[idx..idx + 3].copy_from_slice(&[235, 235, 235]);
        }
    }
    let soa = OklabSoaBuffer::from_rgb_bytes(&rgb, 64, 64).expect("soa");
    let edge_win: [Point2D<f64>; 17] = std::array::from_fn(|k| Point2D::new(32.0, 16.0 + k as f64));
    let f_ok = extract_corner_48(&edge_win, Some(&soa));
    assert!(f_ok[45] > 0.0 && f_ok[45..48].iter().all(|v| v.is_finite()));
}

#[test]
fn reversal_equivariance_and_collinear_prefilter() {
    let win: [Point2D<f64>; 17] = std::array::from_fn(|k| {
        let t = k as f64 - 8.0;
        Point2D::new(t * 4.0, 0.25 * t * t)
    });
    let mut rev = win;
    rev.reverse();
    let res = predict_corner_classes_batch(&[win, rev], None);
    assert_eq!(res[0], res[1]);

    let straight: [Point2D<f64>; 17] = std::array::from_fn(|k| Point2D::new(k as f64 * 5.0, 0.0));
    assert!(is_collinear_vertex(straight[7], straight[8], straight[9]));
    assert_eq!(
        predict_corner_classes_batch(&[straight], None)[0],
        Some(CornerClass::SingleCurve)
    );
}
