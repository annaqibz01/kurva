use super::*;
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
}

#[test]
fn deterministic_output_across_calls() {
    let mut rgb = vec![240u8; 64 * 64 * 3];
    for y in 16..48 {
        for x in 16..48 {
            let i = (y * 64 + x) * 3;
            rgb[i] = 20;
            rgb[i + 1] = 80;
            rgb[i + 2] = 200;
        }
    }
    let a = predict_profile_hint(&rgb, None, 64, 64);
    let b = predict_profile_hint(&rgb, None, 64, 64);
    assert_eq!(a, b);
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
    // 2x-upscaled 32x32 pixel art -> 64x64.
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
    let res_px = quantize_rgba(&to_rgba(&px), 64, 64, QuantizeOptions::default())
        .expect("quantize pixel art");
    assert_eq!(res_px.diagnostics.profile, ArtworkProfile::PixelArt);

    // Smooth gradient 200x200.
    let mut grad = vec![0u8; 200 * 200 * 3];
    for y in 0..200 {
        for x in 0..200 {
            let i = (y * 200 + x) * 3;
            grad[i] = ((x * 255) / 199) as u8;
            grad[i + 1] = ((y * 255) / 199) as u8;
            grad[i + 2] = 128;
        }
    }
    let res_grad = quantize_rgba(&to_rgba(&grad), 200, 200, QuantizeOptions::default())
        .expect("quantize grad");
    assert_eq!(
        res_grad.diagnostics.profile,
        ArtworkProfile::GradientArtwork
    );
}

#[test]
fn synthetic_profile_validation_accuracy_meets_threshold() {
    let mut correct = 0usize;
    let total = 120usize;
    for idx in 0..total {
        let cls = idx % 4;
        let (w, h) = (64usize, 64usize);
        let mut rgb = vec![240u8; w * h * 3];
        match cls {
            0 => {
                // Simulated 8x8 DCT blocking + ringing around central box.
                for y in 0..h {
                    for x in 0..w {
                        let inside = (16..48).contains(&x) && (16..48).contains(&y);
                        let blk = if (x % 8 == 0) || (y % 8 == 0) { 14 } else { 0 };
                        let ring = if (13..51).contains(&x) && !inside && (x % 2 == 0) {
                            10
                        } else {
                            0
                        };
                        let i = (y * w + x) * 3;
                        if inside {
                            rgb[i] = (30 + blk) as u8;
                            rgb[i + 1] = (70 + blk / 2) as u8;
                            rgb[i + 2] = 190;
                        } else {
                            rgb[i] = (240 - blk - ring) as u8;
                            rgb[i + 1] = (240 - blk) as u8;
                            rgb[i + 2] = (240 - ring) as u8;
                        }
                    }
                }
            }
            1 => {
                for y in 12..52 {
                    for x in 12..52 {
                        let i = (y * w + x) * 3;
                        rgb[i] = 20;
                        rgb[i + 1] = 150;
                        rgb[i + 2] = 80;
                    }
                }
            }
            2 => {
                for y in (8..56).step_by(8) {
                    for x in 8..56 {
                        let i = (y * w + x) * 3;
                        rgb[i..i + 3].copy_from_slice(&[20, 20, 20]);
                    }
                }
            }
            _ => {
                for y in 0..h {
                    for x in 0..w {
                        let i = (y * w + x) * 3;
                        rgb[i] = (x * 4) as u8;
                        rgb[i + 1] = (y * 4) as u8;
                        rgb[i + 2] = 128;
                    }
                }
            }
        }
        let feat = extract_profile_features(&rgb, None, w, h);
        let logits = infer_profile_logits(&feat);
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
        acc >= 0.95,
        "profile test accuracy {:.2}% < 95.0%",
        acc * 100.0
    );
}
