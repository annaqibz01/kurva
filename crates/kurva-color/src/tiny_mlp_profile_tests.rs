use super::*;
use crate::kmlp_gemm::{forward_batch, forward_batch_scalar};
use crate::{quantize_rgba, ArtworkProfile, QuantizeOptions};

#[test]
fn degenerate_and_uniform_images_stay_finite() {
    let empty: [u8; 0] = [];
    let f_empty = extract_profile_features(&empty, None, 0, 0);
    assert!(f_empty.iter().all(|v| v.is_finite()));

    let uniform = vec![128u8; 32 * 32 * 3];
    let f_uni = extract_profile_features(&uniform, None, 32, 32);
    assert!(f_uni.iter().all(|v| v.is_finite()));
    let logits = infer_profile_logits(&f_uni);
    assert!(logits.iter().all(|v| v.is_finite()));

    let inf = infer_profile_full(&uniform, None, 32, 32);
    assert!((0.0..=1.0).contains(&inf.estimated_qf));
    assert!(inf.adaptive_mvc_lambda.is_finite());
}

#[test]
fn kmlp_schema_mismatch_simd_scalar_and_env_override() {
    let model = load_profile_model().expect("embedded profile_mlp.bin");
    let mut bad = model.clone();
    bad.feature_schema_hash ^= 0xCAFE_BABE;
    let bad_bytes = bad.to_bytes();
    assert!(matches!(
        KmlpModel::from_bytes(&bad_bytes, KmlpModelKind::Profile, SCHEMA_HASH),
        Err(KmlpError::SchemaHashMismatch { .. })
    ));

    let batch: Vec<f32> = (0..(4 * 64)).map(|i| ((i % 23) as f32) / 23.0).collect();
    let simd_out = forward_batch(&model, &batch, 4);
    let scalar_out = forward_batch_scalar(&model, &batch, 4);
    let max_diff = simd_out
        .iter()
        .zip(scalar_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "SIMD vs scalar max_abs_diff = {max_diff}");

    let mut ov = model.clone();
    ov.temperature = 1.75;
    let path = std::env::temp_dir().join("kurva_test_profile_override.bin");
    std::fs::write(&path, ov.to_bytes()).expect("write temp bin");
    std::env::set_var("KURVA_PROFILE_MLP_PATH", &path);
    let loaded = load_profile_model().expect("override load");
    std::env::remove_var("KURVA_PROFILE_MLP_PATH");
    let _ = std::fs::remove_file(&path);
    assert!((loaded.temperature - 1.75).abs() < 1e-6);
}

#[test]
fn all_64_profile_features_have_nonzero_variance() {
    let (w, h) = (64usize, 64usize);
    let mut imgs: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
    // 1. Flat box with AA & semi-transparent halo alpha.
    let mut flat = vec![240u8; w * h * 3];
    let mut alpha1 = vec![0u8; w * h];
    for y in 14..50 {
        for x in 14..50 {
            let i = y * w + x;
            let dist = (x as i32 - 32).abs().max((y as i32 - 32).abs());
            let t = ((18 - dist) as f32 / 4.0).clamp(0.0, 1.0);
            flat[i * 3] = (240.0 * (1.0 - t) + 20.0 * t).round() as u8;
            flat[i * 3 + 1] = (240.0 * (1.0 - t) + 90.0 * t).round() as u8;
            flat[i * 3 + 2] = (240.0 * (1.0 - t) + 210.0 * t).round() as u8;
            alpha1[i] = if x == 16 || x == 47 { 128 } else { 255 };
        }
    }
    imgs.push((flat, Some(alpha1)));
    // 2. Non-aligned 8x8 JPEG-like grid + 4:2:0 chroma + ringing + dark/white halos.
    let mut blk = vec![200u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let gx = if (x + 3) % 8 == 0 { 24 } else { 0 };
            let gy = if (y + 5) % 8 == 0 { 18 } else { 0 };
            let osc = if x % 2 == 0 { 28 } else { 0 };
            blk[i] = (140 + gx + osc).min(255) as u8;
            blk[i + 1] = (100 + gy + osc).min(255) as u8;
            blk[i + 2] = (180usize.saturating_sub(gx) + osc).min(255) as u8;
        }
    }
    imgs.push((blk, None));
    // 3. Smooth multi-color gradient + wide aspect test.
    let mut grad = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            grad[i] = (x * 4) as u8;
            grad[i + 1] = (y * 4) as u8;
            grad[i + 2] = ((x + y) * 2).min(255) as u8;
        }
    }
    imgs.push((grad, None));
    // 4. Isolated thin 1px/2px glyph components (each area 10..24 px).
    let mut thin = vec![250u8; w * h * 3];
    for gy in (8..56).step_by(12) {
        for gx in (8..56).step_by(12) {
            for dy in 0..7 {
                for dx in [0usize, 1usize] {
                    if dy < 6 || dx == 0 {
                        let i = ((gy + dy) * w + (gx + dx)) * 3;
                        thin[i..i + 3].copy_from_slice(&[15, 20, 30]);
                    }
                }
            }
            for dx in 0..6 {
                let i = (gy * w + (gx + dx)) * 3;
                thin[i..i + 3].copy_from_slice(&[15, 20, 30]);
            }
        }
    }
    imgs.push((thin, None));
    // 5. Tall rectangular 96x48 block image for aspect & dim variance.
    let (rw, rh) = (96usize, 48usize);
    let mut rect = vec![0u8; rw * rh * 3];
    for y in 0..rh {
        for x in 0..rw {
            let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                [230, 60, 40]
            } else {
                [30, 180, 210]
            };
            let i = (y * rw + x) * 3;
            rect[i..i + 3].copy_from_slice(&c);
        }
    }

    let mut feats: Vec<[f32; 64]> = imgs
        .iter()
        .map(|(rgb, a)| extract_profile_features(rgb, a.as_deref(), w, h))
        .collect();
    feats.push(extract_profile_features(&rect, None, rw, rh));

    for dim in 0..64 {
        let min_v = feats.iter().map(|f| f[dim]).fold(f32::INFINITY, f32::min);
        let max_v = feats
            .iter()
            .map(|f| f[dim])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_v - min_v > 1.0e-5,
            "profile feature index {dim} ({}) has zero variance (min={min_v}, max={max_v})",
            PROFILE_FEATURE_NAMES[dim]
        );
    }
}

#[test]
fn pixel_art_and_gradient_profiles_not_regressed() {
    let to_rgba = |rgb: &[u8]| -> Vec<u8> {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect()
    };
    let mut px = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..64 {
            let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                [255, 0, 0]
            } else {
                [0, 0, 255]
            };
            let i = (y * 64 + x) * 3;
            px[i..i + 3].copy_from_slice(&c);
        }
    }
    let res_px =
        quantize_rgba(&to_rgba(&px), 64, 64, QuantizeOptions::default()).expect("pixel art");
    assert_eq!(res_px.diagnostics.profile, ArtworkProfile::PixelArt);

    let mut grad = vec![0u8; 200 * 200 * 3];
    for y in 0..200 {
        for x in 0..200 {
            let i = (y * 200 + x) * 3;
            grad[i] = ((x * 255) / 199) as u8;
            grad[i + 1] = ((y * 255) / 199) as u8;
            grad[i + 2] = 128;
        }
    }
    let res_grad =
        quantize_rgba(&to_rgba(&grad), 200, 200, QuantizeOptions::default()).expect("grad");
    assert_eq!(
        res_grad.diagnostics.profile,
        ArtworkProfile::GradientArtwork
    );
}

#[test]
fn synthetic_profile_validation_accuracy_meets_threshold() {
    let mut correct = 0usize;
    let total = 80usize;
    for idx in 0..total {
        let cls = idx % 4;
        let (w, h) = (64usize, 64usize);
        let mut rgb = vec![240u8; w * h * 3];
        match cls {
            0 => {
                for y in 12..52 {
                    for x in 12..52 {
                        let i = (y * w + x) * 3;
                        rgb[i..i + 3].copy_from_slice(&[20, 150, 80]);
                    }
                }
            }
            1 => {
                for y in (8..56).step_by(8) {
                    for x in 8..56 {
                        let i = (y * w + x) * 3;
                        rgb[i..i + 3].copy_from_slice(&[20, 20, 20]);
                    }
                }
            }
            2 => {
                for y in 0..h {
                    for x in 0..w {
                        let i = (y * w + x) * 3;
                        rgb[i] = (x * 4) as u8;
                        rgb[i + 1] = (y * 4) as u8;
                        rgb[i + 2] = 128;
                    }
                }
            }
            _ => {
                let mut seed = 0x55AA_1234_u64.wrapping_add(idx as u64);
                for y in 0..h {
                    for x in 0..w {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let n = ((seed >> 32) % 45) as u8;
                        let i = (y * w + x) * 3;
                        rgb[i] = ((x * 3) as u8).saturating_add(n);
                        rgb[i + 1] = ((y * 3) as u8).saturating_add(n / 2);
                        rgb[i + 2] = 100u8.saturating_add(n);
                    }
                }
            }
        }
        let feat = extract_profile_features(&rgb, None, w, h);
        let logits = infer_profile_logits(&feat);
        let pred = logits[..4]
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
        acc >= 0.95,
        "profile test accuracy {:.2}% < 95.0%",
        acc * 100.0
    );
}
