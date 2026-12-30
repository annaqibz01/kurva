//! Synthetic corpus, determinism, and mathematical invariant tests for `kurva-color`.

use kurva_color::corpus::{
    make_clean_logo, make_rgba_transparent_logo, make_smooth_gradient, make_thin_stroke_card,
    roundtrip_jpeg,
};
use kurva_color::{
    evaluate_quality, process_rgba, render_contact_sheet, ColorConfig, DenoisePolicy,
};
use kurva_types::{ColorMode, DetailLevel, TRANSPARENT_INDEX};

#[test]
fn clean_logo_bypasses_denoise_and_stays_clean() {
    let img = make_clean_logo(128, 128);
    let cfg = ColorConfig::default();
    let raster = process_rgba(&img, &cfg).expect("process clean logo");
    let diag = raster.diagnostics.as_ref().expect("diagnostics");

    assert!(!diag.denoise_applied, "clean PNG must bypass denoising");
    let report = evaluate_quality(&img, &raster, 0.0);
    assert!(
        report.oklab_de_mean < 0.02,
        "de_mean={}",
        report.oklab_de_mean
    );
    assert_eq!(report.micro_island_count, 0);
    assert!(report.palette_size <= 6);
}

#[test]
fn degraded_jpeg_triggers_denoise_and_bounds_fragmentation() {
    let clean = make_clean_logo(128, 128);
    let jpeg = roundtrip_jpeg(&clean, 15).expect("jpeg encode/decode");
    let cfg = ColorConfig {
        mode: ColorMode::Logo,
        level: DetailLevel::Med,
        denoise_override: DenoisePolicy::Auto,
        ..ColorConfig::default()
    };
    let raster = process_rgba(&jpeg, &cfg).expect("process jpeg q15");
    let diag = raster.diagnostics.as_ref().expect("diagnostics");
    let report = evaluate_quality(&jpeg, &raster, 0.0);

    assert!(
        diag.denoise_applied,
        "degraded JPEG should trigger denoising"
    );
    assert!(report.palette_size <= 16);
    assert!(report.micro_island_count <= 20);
}

#[test]
fn rgba_transparency_preserves_reserved_index_and_alpha_map() {
    let img = make_rgba_transparent_logo(128, 128);
    let raster = process_rgba(&img, &ColorConfig::default()).expect("process rgba");
    assert!(raster.validate().is_ok());

    let diag = raster.diagnostics.as_ref().expect("diagnostics");
    assert!(diag.has_transparency);
    assert!(diag.semi_transparent_ratio > 0.0);
    assert!(raster.indices.contains(&TRANSPARENT_INDEX));
    assert_eq!(raster.alpha_map.len(), (128 * 128) as usize);
    assert!(raster.alpha_map.iter().any(|&a| a > 0 && a < 255));

    // T-01: soft shadow is isolated into translucent_mask, keeping opaque palette pure teal (1).
    assert_eq!(
        raster.palette.len(),
        1,
        "opaque palette must exclude shadow"
    );
    assert!(!raster.translucent_mask.is_empty());
    for (i, &is_trans) in raster.translucent_mask.iter().enumerate() {
        if is_trans {
            assert_eq!(raster.indices[i], TRANSPARENT_INDEX);
        }
    }
    let report = evaluate_quality(&img, &raster, 0.0);
    assert_eq!(report.micro_island_count, 0);
    assert!(report.translucent_pixel_count > 0);
}

#[test]
fn thin_strokes_are_retained() {
    let img = make_thin_stroke_card(128, 128);
    let cfg = ColorConfig {
        mode: ColorMode::Logo,
        level: DetailLevel::Med,
        ..ColorConfig::default()
    };
    let raster = process_rgba(&img, &cfg).expect("process thin strokes");
    let report = evaluate_quality(&img, &raster, 0.0);
    assert!(report.palette_size >= 2);
    assert!(report.oklab_de_mean < 0.05);
}

#[test]
fn smooth_gradient_is_detected() {
    let img = make_smooth_gradient(128, 128);
    let cfg = ColorConfig {
        mode: ColorMode::LogoAa,
        level: DetailLevel::Low,
        detect_gradients: true,
        ..ColorConfig::default()
    };
    let raster = process_rgba(&img, &cfg).expect("process gradient");
    assert!(
        !raster.gradient_candidates.is_empty(),
        "expected at least one gradient candidate"
    );
    for cand in &raster.gradient_candidates {
        assert!(cand.r_squared.is_finite());
        assert!(cand.r_squared >= 0.80);
    }
}

#[test]
fn pipeline_is_deterministic_and_contact_sheet_dimensions_match() {
    let img = make_clean_logo(64, 64);
    let cfg = ColorConfig::default();
    let r1 = process_rgba(&img, &cfg).expect("run 1");
    let r2 = process_rgba(&img, &cfg).expect("run 2");
    assert_eq!(r1, r2, "pipeline must be bit-deterministic across runs");

    for s in &r1.unmix_samples {
        assert!(s.w_primary.is_finite());
        assert!(s.w_secondary.is_finite());
        assert!(s.residual.is_finite());
    }

    let sheet = render_contact_sheet(&img, &r1).expect("render contact sheet");
    let (_, header_h, sep, _) = kurva_color::visualize::contact_sheet_metrics(64);
    assert_eq!(sheet.width(), 64 * 3 + sep * 2);
    assert_eq!(sheet.height(), (64 + header_h) * 2 + sep);
}

#[test]
fn convex_gate_blocks_third_party_intrusion_on_aa_ramp() {
    use kurva_color::colorspace::WorkingBuffer;
    use kurva_color::convex_gate::apply_convex_gate;
    use kurva_types::ColorRgb;

    // 5x5 image: top rows white (0), bottom rows black (1), middle center pixel is a 50/50
    // linear-light gray blend mistakenly labeled as a 3rd color green (2).
    let mut img = image::RgbaImage::from_pixel(5, 5, image::Rgba([255, 255, 255, 255]));
    for y in 3..5 {
        for x in 0..5 {
            img.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
        }
    }
    for x in 0..5 {
        img.put_pixel(x, 2, image::Rgba([188, 188, 188, 255]));
    }

    let buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    let palette = vec![
        ColorRgb::new(255, 255, 255),
        ColorRgb::new(0, 0, 0),
        ColorRgb::new(0, 200, 0),
    ];
    let mut indices = vec![
        0, 0, 0, 0, 0, // row 0
        0, 0, 0, 0, 0, // row 1
        2, 2, 2, 2, 2, // row 2: bogus 3rd-party label
        1, 1, 1, 1, 1, // row 3
        1, 1, 1, 1, 1, // row 4
    ];
    let stroke_mask = vec![false; 25];

    let snapped = apply_convex_gate(&buf, &palette, &mut indices, &stroke_mask, 0.065);
    assert!(snapped >= 5, "expected bogus midpoint pixels to snap");
    assert!(!indices.contains(&2), "3rd-party label must be eliminated");
}

#[test]
fn cfl_cleans_neutral_cast_and_preserves_saturated_color() {
    use kurva_color::colorspace::WorkingBuffer;
    use kurva_color::preprocess_cfl::apply_cfl_guided_filter;

    let mut img = image::RgbaImage::from_pixel(16, 16, image::Rgba([240, 243, 239, 255]));
    for y in 0..16 {
        for x in 8..16 {
            img.put_pixel(x, y, image::Rgba([220, 40, 50, 255]));
        }
    }
    let mut buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    let before_neutral = buf.pixel_oklab(2 * 16 + 2);
    let before_red = buf.pixel_oklab(2 * 16 + 13);

    apply_cfl_guided_filter(&mut buf, 1, 0.002, 0.025);
    let after_neutral = buf.pixel_oklab(2 * 16 + 2);
    let after_red = buf.pixel_oklab(2 * 16 + 13);

    let neutral_c_before =
        (before_neutral.a * before_neutral.a + before_neutral.b * before_neutral.b).sqrt();
    let neutral_c_after =
        (after_neutral.a * after_neutral.a + after_neutral.b * after_neutral.b).sqrt();
    assert!(
        neutral_c_after < neutral_c_before,
        "neutral cast should contract: {neutral_c_before} -> {neutral_c_after}"
    );
    let red_c_after = (after_red.a * after_red.a + after_red.b * after_red.b).sqrt();
    let red_c_before = (before_red.a * before_red.a + before_red.b * before_red.b).sqrt();
    assert!(
        red_c_after > red_c_before * 0.85,
        "saturated red must stay vivid"
    );
}

#[test]
fn collinear_non_core_prune_drops_phantom_aa_gray() {
    use kurva_color::colorspace::{srgb_to_oklab, WorkingBuffer};
    use kurva_color::palette_prune::prune_collinear_non_core_entries;
    use kurva_types::ColorRgb;

    let mut img = image::RgbaImage::from_pixel(12, 12, image::Rgba([255, 255, 255, 255]));
    for y in 6..12 {
        for x in 0..12 {
            img.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
        }
    }
    let buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    let mut core_mask = vec![true; buf.len()];
    // Mark a tiny 2-pixel fringe as non-core.
    core_mask[5 * 12] = false;
    core_mask[5 * 12 + 1] = false;

    let mut palette = vec![
        srgb_to_oklab(ColorRgb::new(0, 0, 0)),
        srgb_to_oklab(ColorRgb::new(188, 188, 188)),
        srgb_to_oklab(ColorRgb::new(255, 255, 255)),
    ];
    prune_collinear_non_core_entries(&buf, &core_mask, &mut palette, 0.035);
    assert_eq!(palette.len(), 2, "phantom AA gray must be pruned");
}
