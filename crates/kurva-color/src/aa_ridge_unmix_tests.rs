use crate::aa_ridge_unmix::{absorb_monotonic_aa_ramps, detect_morphological_ridges};
use crate::alpha::classify_rgba;
use crate::{quantize_rgba, QuantizeOptions};

#[test]
fn thin_hatching_ridge_is_detected_and_survives_quantization() {
    let (w, h) = (16, 16);
    let mut rgba = vec![255_u8; w * h * 4];
    for y in 0..h {
        let idx = (y * w + 8) * 4;
        rgba[idx] = 10;
        rgba[idx + 1] = 10;
        rgba[idx + 2] = 10;
    }
    let (alpha, rgb) = classify_rgba(&rgba, w, h);
    let lab = crate::oklab::raster(&rgb);
    let mask = detect_morphological_ridges(&lab, &alpha, w, h);
    assert!(mask[8 * w + 8], "1 px dark ridge must be detected");

    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize");
    let ridge_idx = res.raster.indices[8 * w + 8];
    let bg_idx = res.raster.indices[8 * w + 2];
    assert_ne!(
        ridge_idx, bg_idx,
        "1 px hatching line must survive quantization"
    );
}

#[test]
fn monotonic_aa_ramp_snaps_without_spurious_halo() {
    let (w, h) = (12, 7);
    let n = w * h;
    let rgba = vec![255_u8; n * 4];
    let (alpha, _) = classify_rgba(&rgba, w, h);
    let mut lab = vec![[1.0_f32, 0.0, 0.0]; n];
    let mut indices = vec![0_u8; n];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x < 5 {
                lab[idx] = [0.0, 0.0, 0.0];
                indices[idx] = 0;
            } else if x == 5 {
                lab[idx] = [0.42, 0.0, 0.0];
                indices[idx] = 2; // intermediate gray halo
            } else {
                lab[idx] = [1.0, 0.0, 0.0];
                indices[idx] = 1;
            }
        }
    }
    let palette_lab = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.42, 0.0, 0.0]];
    let ridge_mask = vec![false; n];
    let cov =
        absorb_monotonic_aa_ramps(&lab, &palette_lab, &ridge_mask, &alpha, &mut indices, w, h);
    for y in 1..(h - 1) {
        let idx = y * w + 5;
        assert_ne!(
            indices[idx], 2,
            "gray halo at ({}, {}) must snap to plateau",
            5, y
        );
        assert!(cov[idx].is_finite() && (0.0..=1.0).contains(&cov[idx]));
    }
}

#[test]
fn degenerate_and_non_finite_inputs_are_safe() {
    let (empty_alpha, _) = classify_rgba(&[], 0, 0);
    let mask = detect_morphological_ridges(&[], &empty_alpha, 0, 0);
    assert!(mask.is_empty());

    let rgba = vec![255_u8; 9 * 4];
    let (alpha, _) = classify_rgba(&rgba, 3, 3);
    let mut indices = vec![0_u8; 9];
    let lab = vec![[f32::NAN, 0.0, 0.0]; 9];
    let cov = absorb_monotonic_aa_ramps(
        &lab,
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        &[false; 9],
        &alpha,
        &mut indices,
        3,
        3,
    );
    assert!(cov.iter().all(|w| w.is_finite()));
}

#[test]
fn shaded_monochrome_emblem_routes_to_crisp_logo() {
    let (w, h) = (64, 64);
    let mut rgba = vec![245_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let v = if !(8..56).contains(&x) || !(8..56).contains(&y) {
                12
            } else {
                (60 + (x * 2)) as u8
            };
            rgba[idx] = v;
            rgba[idx + 1] = v;
            rgba[idx + 2] = v;
        }
    }
    let (alpha, rgb) = classify_rgba(&rgba, w, h);
    assert!(crate::profile::is_shaded_monochrome_emblem(
        &rgb, &alpha, w, h
    ));
    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize");
    assert_eq!(
        res.diagnostics.profile,
        crate::ArtworkProfile::CrispLogoText
    );
}

#[test]
fn small_typography_and_pixel_art_bypass_aa_ramp_snapping() {
    let (w, h) = (32, 32);
    let mut rgba = vec![255_u8; w * h * 4];
    for by in 0..8 {
        for bx in 0..8 {
            let val = if (bx + by) % 2 == 0 { 0 } else { 255 };
            for dy in 0..4 {
                for dx in 0..4 {
                    let idx = ((by * 4 + dy) * w + (bx * 4 + dx)) * 4;
                    rgba[idx] = val;
                    rgba[idx + 1] = val;
                    rgba[idx + 2] = val;
                }
            }
        }
    }
    let (alpha, rgb) = classify_rgba(&rgba, w, h);
    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize pixel art");
    assert_eq!(res.diagnostics.profile, crate::ArtworkProfile::PixelArt);
    let upscale = crate::profile::detect_integer_upscale(&rgb, w, h);
    assert!(upscale.is_some());
    assert_eq!(alpha.transparent_count, 0);
}
