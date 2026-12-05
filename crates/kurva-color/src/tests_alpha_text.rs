use crate::{quantize_rgba, ArtworkProfile, QuantizeOptions, TRANSPARENT_INDEX};

#[test]
fn transparent_png_excludes_alpha_background_and_premultiplied_black_halo() {
    let (w, h) = (24, 24);
    let mut rgba = vec![0_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if (6..18).contains(&x) && (6..18).contains(&y) {
                if x == 6 || x == 17 || y == 6 || y == 17 {
                    // Premultiplied bright red AA border (darkened toward black).
                    rgba[idx..idx + 4].copy_from_slice(&[140, 14, 14, 160]);
                } else {
                    rgba[idx..idx + 4].copy_from_slice(&[225, 22, 22, 255]);
                }
            } else if (4..20).contains(&x) && (4..20).contains(&y) {
                // Outer transparent AA fringe.
                rgba[idx..idx + 4].copy_from_slice(&[45, 4, 4, 50]);
            }
        }
    }

    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert!(res.diagnostics.has_transparency);
    assert_eq!(
        res.raster.palette.len(),
        1,
        "transparent background and premultiplied halo must not create extra palette entries: {:?}",
        res.raster.palette
    );
    assert!(res.raster.palette[0].r > 200 && res.raster.palette[0].g < 40);
    assert_eq!(res.raster.indices[0], TRANSPARENT_INDEX);
    assert_eq!(res.raster.indices[6 * w + 6], 0);
}

#[test]
fn wide_three_pixel_aa_band_resolves_without_gray_halo() {
    let (w, h) = (20, 12);
    let mut rgb_a = vec![0_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let c = match x {
                0..=6 => [15, 35, 160],
                7 => [70, 82, 175],
                8 => [135, 138, 195],
                9 => [195, 195, 225],
                _ => [250, 250, 250],
            };
            rgb_a[idx..idx + 3].copy_from_slice(&c);
            rgb_a[idx + 3] = 255;
        }
    }

    let res = quantize_rgba(&rgb_a, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert_eq!(
        res.raster.palette.len(),
        2,
        "wide 3-px AA ramp must collapse to 2 pure colors: {:?}",
        res.raster.palette
    );
    let left_id = res.raster.indices[0];
    let right_id = res.raster.indices[w - 1];
    assert_ne!(left_id, right_id);
    for y in 0..h {
        for x in 0..w {
            let id = res.raster.indices[y * w + x];
            assert!(id == left_id || id == right_id);
        }
    }
}

#[test]
fn small_typography_stems_counters_and_i_dot_survive_cleanup() {
    let (w, h) = (24, 24);
    let mut rgba = vec![255_u8; w * h * 4];
    let set_dark = |buf: &mut [u8], x: usize, y: usize| {
        let idx = (y * w + x) * 4;
        buf[idx] = 20;
        buf[idx + 1] = 20;
        buf[idx + 2] = 20;
    };

    // Letter 'i' stem + isolated 1x1 dot separated by 2 white rows.
    set_dark(&mut rgba, 6, 5);
    for y in 8..16 {
        set_dark(&mut rgba, 6, y);
    }

    // Narrow 1-px vertical hollow counter between two 1-px stems (x=13 and x=15).
    for y in 8..16 {
        set_dark(&mut rgba, 13, y);
        set_dark(&mut rgba, 15, y);
    }

    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert_eq!(res.raster.palette.len(), 2);
    let bg = res.raster.indices[0];
    let fg = res.raster.indices[10 * w + 6];
    assert_ne!(bg, fg);
    assert_eq!(
        res.raster.indices[5 * w + 6],
        fg,
        "isolated i-dot must survive despeckle"
    );
    assert_eq!(
        res.raster.indices[11 * w + 14],
        bg,
        "1-px counter valley must stay open"
    );
    assert!(matches!(
        res.diagnostics.profile,
        ArtworkProfile::CrispLogoText | ArtworkProfile::PixelSharp
    ));
}

#[test]
fn auto_k_finds_exact_palette_for_five_color_logo() {
    let (w, h) = (40, 40);
    let mut rgba = vec![255_u8; w * h * 4];
    let colors = [[15, 25, 45], [210, 35, 45], [240, 185, 25], [30, 150, 80]];
    for (block, &[r, g, b]) in colors.iter().enumerate() {
        let bx = (block % 2) * 16 + 4;
        let by = (block / 2) * 16 + 4;
        for y in by..(by + 12) {
            for x in bx..(bx + 12) {
                let idx = (y * w + x) * 4;
                rgba[idx] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
            }
        }
    }

    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert_eq!(res.raster.palette.len(), 5);
    assert_eq!(res.auto_tuning.colors, 5);
}

#[test]
fn protects_medium_contrast_stroke_and_isolated_ink_dot() {
    let (w, h) = (9, 9);
    let bg = crate::oklab::from_srgb(kurva_types::ColorRgb::new(250, 250, 250));
    let fg = crate::oklab::from_srgb(kurva_types::ColorRgb::new(105, 105, 105));
    let mut lab = vec![bg; w * h];
    for y in 2..7 {
        lab[y * w + 3] = fg;
        lab[y * w + 5] = fg;
    }
    let alpha = crate::alpha::AlphaMap::all_opaque(w * h);
    let masks = crate::stroke::protect_strokes(&lab, &alpha, w, h);
    assert!(masks.thin_strokes[4 * w + 3]);
    assert!(masks.thin_strokes[4 * w + 5]);
    assert!(masks.protected_valleys[4 * w + 4] || masks.thin_strokes[4 * w + 4]);

    let (dw, dh) = (7, 7);
    let mut dot_lab =
        vec![crate::oklab::from_srgb(kurva_types::ColorRgb::new(255, 255, 255)); dw * dh];
    dot_lab[3 * dw + 3] = crate::oklab::from_srgb(kurva_types::ColorRgb::new(10, 10, 10));
    let dot_masks = crate::stroke::protect_strokes(
        &dot_lab,
        &crate::alpha::AlphaMap::all_opaque(dw * dh),
        dw,
        dh,
    );
    assert!(dot_masks.thin_strokes[3 * dw + 3]);
}

#[test]
fn collinear_halo_pruner_drops_orange_white_halo_and_keeps_gray_text() {
    let (w, h) = (32, 32);
    let mut rgba = vec![255_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let c = if x < 14 {
                [233, 84, 32]
            } else if x == 14 || x == 15 {
                [244, 174, 150]
            } else if (20..26).contains(&x) && (8..24).contains(&y) {
                [103, 107, 117]
            } else {
                [255, 255, 255]
            };
            rgba[idx..idx + 3].copy_from_slice(&c);
        }
    }

    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert_eq!(
        res.raster.palette.len(),
        3,
        "expected orange, white, and gray text without orange-white AA halo: {:?}",
        res.raster.palette
    );
}
