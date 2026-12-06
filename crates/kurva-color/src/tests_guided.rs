use kurva_types::ColorRgb;

use crate::alpha::AlphaMap;
use crate::guided::{guided_chroma_filter, reestimate_interior_palette, DEFAULT_GUIDED_EPS};
use crate::palette::PaletteModel;

#[test]
fn guided_filter_preserves_sharp_step_edge_without_overshoot() {
    let (w, h) = (24, 16);
    let black = [0.05_f32, 0.0, 0.0];
    let red = [0.62_f32, 0.22, 0.12];
    let mut lab = vec![black; w * h];
    for y in 0..h {
        for x in (w / 2)..w {
            lab[y * w + x] = red;
        }
    }
    let alpha = AlphaMap::all_opaque(w * h);
    let out = guided_chroma_filter(&lab, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);

    for (idx, px) in out.iter().enumerate() {
        let x = idx % w;
        assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        assert!(
            px[1] >= -1e-4 && px[1] <= red[1] + 1e-4,
            "overshoot/undershoot at x={x}: a={}",
            px[1]
        );
        assert!(
            px[2] >= -1e-4 && px[2] <= red[2] + 1e-4,
            "overshoot/undershoot at x={x}: b={}",
            px[2]
        );
    }
    assert!(out[8 * w + (w / 2 - 1)][1] < 0.04);
    assert!(out[8 * w + (w / 2)][1] > 0.18);
}

#[test]
fn guided_filter_smooths_jpeg_chroma_bleed() {
    let (w, h) = (24, 24);
    let mut lab = vec![[0.85_f32, 0.0, 0.0]; w * h];
    for y in 0..h {
        for x in 0..w {
            let block_sign = if ((x / 2) + (y / 2)) % 2 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            lab[y * w + x][1] = 0.03 * block_sign;
            lab[y * w + x][2] = -0.02 * block_sign;
        }
    }
    let alpha = AlphaMap::all_opaque(w * h);
    let out = guided_chroma_filter(&lab, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);

    let max_chroma = out
        .iter()
        .map(|px| px[1].abs().max(px[2].abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        max_chroma < 0.012,
        "expected chroma bleed suppression, got max_chroma={max_chroma}"
    );
}

#[test]
fn guided_filter_mirror_equivariance_and_uniform_finite() {
    let (w, h) = (18, 14);
    let mut lab = vec![[0.5_f32, 0.04, -0.03]; w * h];
    let alpha = AlphaMap::all_opaque(w * h);
    let flat_out = guided_chroma_filter(&lab, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);
    for px in &flat_out {
        assert!(px[1].is_finite() && px[2].is_finite());
        assert!((px[1] - 0.04).abs() < 1e-5);
        assert!((px[2] + 0.03).abs() < 1e-5);
    }

    for y in 0..h {
        for x in 0..w {
            let t = ((x * 3 + y * 5) % 11) as f32 * 0.05;
            lab[y * w + x] = [0.2 + t, 0.1 * t - 0.02, -0.08 * t + 0.01];
        }
    }
    let out = guided_chroma_filter(&lab, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);

    let mut lab_h = vec![[0.0_f32; 3]; w * h];
    let mut lab_v = vec![[0.0_f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            lab_h[y * w + (w - 1 - x)] = lab[y * w + x];
            lab_v[(h - 1 - y) * w + x] = lab[y * w + x];
        }
    }
    let out_h = guided_chroma_filter(&lab_h, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);
    let out_v = guided_chroma_filter(&lab_v, &alpha, w, h, 2, DEFAULT_GUIDED_EPS);

    for y in 0..h {
        for x in 0..w {
            let p = out[y * w + x];
            let ph = out_h[y * w + (w - 1 - x)];
            let pv = out_v[(h - 1 - y) * w + x];
            assert!((p[1] - ph[1]).abs() < 1e-6 && (p[2] - ph[2]).abs() < 1e-6);
            assert!((p[1] - pv[1]).abs() < 1e-6 && (p[2] - pv[2]).abs() < 1e-6);
        }
    }
}

#[test]
fn interior_palette_reestimation_recovers_clean_color_and_falls_back_for_thin_glyph() {
    let (w, h) = (16, 16);
    let mut indices = vec![0_u8; w * h];
    // Thin 2-px wide glyph (0 pure 5x5 interior pixels) for label 1.
    for y in 4..12 {
        indices[y * w + 7] = 1;
        indices[y * w + 8] = 1;
    }
    let true_bg = [0.92_f32, 0.01, -0.01];
    let mut lab = vec![true_bg; w * h];
    // Corrupt boundary pixels with halo drift.
    for y in 0..h {
        for x in 0..w {
            if x < 2 || x >= w - 2 || y < 2 || y >= h - 2 || indices[y * w + x] == 1 {
                lab[y * w + x] = [0.40, 0.15, -0.10];
            }
        }
    }

    let orig_fg = [0.25_f32, 0.10, 0.05];
    let mut palette = PaletteModel {
        lab: vec![[0.80, 0.05, -0.05], orig_fg],
        rgb: vec![ColorRgb::new(200, 200, 200), ColorRgb::new(40, 20, 10)],
    };
    let kinds = vec![crate::gradient::PixelKind::FlatInterior; w * h];
    reestimate_interior_palette(&mut palette, &lab, &kinds, &indices, w, h);

    assert!((palette.lab[0][0] - true_bg[0]).abs() < 1e-5);
    assert!((palette.lab[0][1] - true_bg[1]).abs() < 1e-5);
    assert!((palette.lab[1][0] - orig_fg[0]).abs() < 1e-6);
}

#[test]
fn denoise_clean_and_gradient_canvases_score_zero() {
    let (w, h) = (24, 24);
    let lab = vec![[0.8, 0.01, -0.02]; w * h];
    let alpha = AlphaMap::all_opaque(w * h);
    let (out, score) = crate::denoise::maybe_denoise(&lab, &alpha, w, h);
    assert!(score < 1e-6);
    assert_eq!(out, lab);

    let mut grad = vec![[0.0, 0.0, 0.0]; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = x as f32 / (w - 1) as f32;
            grad[y * w + x] = [0.2 + 0.6 * t, 0.01 * t, -0.01 * t];
        }
    }
    assert!(crate::denoise::estimate_jpeg_noise(&grad, &alpha, w, h) < 1e-6);
}

#[test]
fn denoise_triggers_on_8x8_blocks_and_ringing_without_blurring_stroke() {
    let (w, h) = (24, 24);
    let mut lab = vec![[0.9, 0.0, 0.0]; w * h];
    for y in 0..h {
        for x in 0..w {
            if (x / 8) % 2 == 1 {
                lab[y * w + x][0] = 0.85;
            }
            if x == 12 && (4..20).contains(&y) {
                lab[y * w + x] = [0.1, 0.0, 0.0];
            }
        }
    }
    let alpha = AlphaMap::all_opaque(w * h);
    let (out, score) = crate::denoise::maybe_denoise(&lab, &alpha, w, h);
    assert!(score >= 0.00055);
    assert!(out[12 * w + 12][0] < 0.15);

    let mut ring = vec![[0.9, 0.0, 0.0]; w * h];
    for y in 0..h {
        for x in 0..w {
            if (x + y) % 2 == 1 {
                ring[y * w + x][0] = 0.92;
            }
        }
    }
    assert!(crate::denoise::estimate_jpeg_noise(&ring, &alpha, w, h) >= 0.00055);
}
