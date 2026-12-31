//! Unit and regression tests for `ColorMode::Photo` palette tuning.

use kurva_color::colorspace::{rgb_u8_to_oklab, srgb_lut, WorkingBuffer};
use kurva_color::config::resolve_params;
use kurva_color::histogram_srgb::WeightedOklabBin;
use kurva_color::palette_prune::{prune_halo_entries_from_bins_with_opts, HaloPruneOptions};
use kurva_color::quantize_bins::merge_close_palette_entries_bins;
use kurva_color::quantize_kmeans::quantize_from_srgb_histogram;
use kurva_types::{ColorMode, DetailLevel};

fn make_bin(srgb: [u8; 3], count: u64) -> WeightedOklabBin {
    let lut = srgb_lut();
    WeightedOklabBin {
        lab: rgb_u8_to_oklab(srgb),
        srgb,
        linear: [
            lut[srgb[0] as usize],
            lut[srgb[1] as usize],
            lut[srgb[2] as usize],
        ],
        count,
        weight: count as f64,
    }
}

#[test]
fn photo_halo_prune_preserves_small_accent_dropped_by_logo_profile() {
    let dominant_skin = [218, 184, 162];
    let lip_accent = [208, 162, 148];
    let background = [42, 74, 58];

    // Accent represents 0.3% of total opaque pixels (below Logo 0.6%, above Photo 0.1%).
    let bins = vec![
        make_bin(dominant_skin, 5_000),
        make_bin(background, 4_970),
        make_bin(lip_accent, 30),
    ];
    let initial = vec![
        rgb_u8_to_oklab(dominant_skin),
        rgb_u8_to_oklab(background),
        rgb_u8_to_oklab(lip_accent),
    ];

    let mut logo_pal = initial.clone();
    prune_halo_entries_from_bins_with_opts(&bins, &mut logo_pal, 0.035, HaloPruneOptions::LOGO);
    assert_eq!(
        logo_pal.len(),
        2,
        "LOGO profile should prune the 0.3% near-dominant accent"
    );

    let mut photo_pal = initial;
    prune_halo_entries_from_bins_with_opts(&bins, &mut photo_pal, 0.020, HaloPruneOptions::PHOTO);
    assert_eq!(
        photo_pal.len(),
        3,
        "PHOTO profile must keep the 0.3% lip accent"
    );
}

#[test]
fn merge_near_black_disabled_keeps_dark_entries_separate_in_photo() {
    // Two dark tones separated in Oklab L (> 0.020) yet very close in linear RGB (< 0.015).
    let near_black = [4, 4, 4];
    let deep_brown = [28, 20, 16];
    let bins = vec![make_bin(near_black, 200), make_bin(deep_brown, 200)];
    let initial = vec![rgb_u8_to_oklab(near_black), rgb_u8_to_oklab(deep_brown)];

    let mut photo_pal = initial.clone();
    merge_close_palette_entries_bins(&bins, &mut photo_pal, 0.020, false);
    assert_eq!(
        photo_pal.len(),
        2,
        "disabling near-black linear merge must keep distinct dark tones separate"
    );

    let mut logo_pal = initial;
    merge_close_palette_entries_bins(&bins, &mut logo_pal, 0.020, true);
    assert_eq!(
        logo_pal.len(),
        1,
        "enabling near-black linear merge must preserve legacy Logo collapse"
    );
}

#[test]
fn photo_presets_are_monotonic() {
    let low = resolve_params(ColorMode::Photo, DetailLevel::Low, None);
    let med = resolve_params(ColorMode::Photo, DetailLevel::Med, None);
    let high = resolve_params(ColorMode::Photo, DetailLevel::High, None);

    assert!(low.merge_delta_e > med.merge_delta_e);
    assert!(med.merge_delta_e > high.merge_delta_e);
    assert!(low.rare_accent_de > med.rare_accent_de);
    assert!(med.rare_accent_de > high.rare_accent_de);
}

#[test]
fn quantize_photo_mode_is_deterministic() {
    let mut img = image::RgbaImage::new(48, 48);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((x * 5) % 256) as u8;
        let g = ((y * 5) % 256) as u8;
        let b = (((x + y) * 3) % 256) as u8;
        *px = image::Rgba([r, g, b, 255]);
    }
    let buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    let core_mask = vec![true; buf.len()];
    let params = resolve_params(ColorMode::Photo, DetailLevel::Med, None);

    let first = quantize_from_srgb_histogram(&buf, &core_mask, ColorMode::Photo, 0.0, &params);
    let second = quantize_from_srgb_histogram(&buf, &core_mask, ColorMode::Photo, 0.0, &params);
    assert_eq!(first.palette_rgb, second.palette_rgb);
}
