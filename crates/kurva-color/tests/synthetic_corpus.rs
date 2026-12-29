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
    assert_eq!(sheet.width(), 64 * 5 + 2 * 4);
    assert_eq!(sheet.height(), 64 + 16);
}
