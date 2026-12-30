//! Deterministic invariant tests for the sRGB-first `kurva-color` modules.

use kurva_color::colorspace::WorkingBuffer;
use kurva_color::config::resolve_params;
use kurva_color::histogram_srgb::{
    bins_to_oklab, preflatten_histogram, HistResolution, SrgbHistBin,
};
use kurva_color::island_cleanup::prune_unused_palette_entries;
use kurva_color::region_grow::grow_regions_watershed;
use kurva_color::segment_mrf::relax_labels_mrf;
use kurva_types::{ColorMode, ColorRgb, DetailLevel, TRANSPARENT_INDEX};

fn make_bin(rgb: [u8; 3], count: u64) -> SrgbHistBin {
    let mut b = SrgbHistBin::default();
    for _ in 0..count {
        b.add(rgb, 1.0);
    }
    b
}

#[test]
fn histogram_resolution_matches_mode() {
    assert_eq!(
        HistResolution::for_mode(ColorMode::Logo),
        HistResolution::Bits5
    );
    assert_eq!(
        HistResolution::for_mode(ColorMode::LogoAa),
        HistResolution::Bits5
    );
    assert_eq!(
        HistResolution::for_mode(ColorMode::Photo),
        HistResolution::Bits6
    );
    assert_eq!(HistResolution::Bits5.len(), 32 * 32 * 32);
    assert_eq!(HistResolution::Bits6.len(), 64 * 64 * 64);
}

#[test]
fn preflatten_dual_condition_preserves_clean_png_and_merges_jpeg_shadow_noise() {
    let res = HistResolution::Bits5;
    let k_black = res.key([0, 0, 0]) as u32;
    let k_charcoal = res.key([17, 17, 17]) as u32;

    // Clean PNG: noise_floor_srgb near 0 preserves distinct charcoal accent.
    let mut clean_bins = vec![
        (k_black, make_bin([0, 0, 0], 10_000)),
        (k_charcoal, make_bin([15, 15, 15], 20)),
    ];
    let merged_clean = preflatten_histogram(&mut clean_bins, 0.5, 0.005);
    assert_eq!(merged_clean, 0);
    assert_eq!(clean_bins.len(), 2);

    // Noisy JPEG: noise_floor_srgb >= sRGB dist(17,17,17) and ratio < 0.005 merges noise.
    let mut noisy_bins = vec![
        (k_black, make_bin([0, 0, 0], 10_000)),
        (k_charcoal, make_bin([17, 17, 17], 20)),
    ];
    let merged_noisy = preflatten_histogram(&mut noisy_bins, 30.0, 0.005);
    assert_eq!(merged_noisy, 1);
    assert_eq!(noisy_bins.len(), 1);
    assert_eq!(noisy_bins[0].1.count, 10_020);

    // Large real population (>= ratio cap) is preserved even when close to black.
    let mut real_dark_bins = vec![
        (k_black, make_bin([0, 0, 0], 10_000)),
        (k_charcoal, make_bin([17, 17, 17], 500)),
    ];
    let merged_real = preflatten_histogram(&mut real_dark_bins, 30.0, 0.005);
    assert_eq!(merged_real, 0);
    assert_eq!(real_dark_bins.len(), 2);

    let ok_bins = bins_to_oklab(&noisy_bins);
    assert_eq!(ok_bins.len(), 1);
    assert!(ok_bins[0].lab.is_finite());
}

#[test]
fn prune_unused_palette_entries_remaps_canonically() {
    let mut pal = vec![
        ColorRgb::new(0, 0, 0),       // 0: used
        ColorRgb::new(17, 17, 17),    // 1: dead
        ColorRgb::new(255, 255, 255), // 2: used
        ColorRgb::new(128, 128, 128), // 3: dead
    ];
    let mut indices = vec![0, 2, TRANSPARENT_INDEX, 2, 0];

    let removed = prune_unused_palette_entries(&mut pal, &mut indices);
    assert_eq!(removed, 2);
    assert_eq!(pal.len(), 2);
    assert_eq!(pal[0], ColorRgb::new(0, 0, 0));
    assert_eq!(pal[1], ColorRgb::new(255, 255, 255));
    assert_eq!(indices, vec![0, 1, TRANSPARENT_INDEX, 1, 0]);
}

#[test]
fn bucket_watershed_and_active_mrf_are_deterministic_and_complete() {
    let mut img = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 255]));
    for y in 0..32 {
        for x in 16..32 {
            img.put_pixel(x, y, image::Rgba([255, 255, 255, 255]));
        }
    }
    let buf = WorkingBuffer::from_rgba(&img).expect("buf");
    let pal = vec![ColorRgb::new(0, 0, 0), ColorRgb::new(255, 255, 255)];
    let mut core = vec![false; buf.len()];
    core[16 * 32 + 4] = true;
    core[16 * 32 + 27] = true;

    let labels_a = grow_regions_watershed(&buf, &pal, &core);
    let labels_b = grow_regions_watershed(&buf, &pal, &core);
    assert_eq!(labels_a, labels_b);
    assert!(labels_a.iter().all(|&l| l < 2));

    let mut relaxed = labels_a;
    // Inject a single isolated wrong label and verify active-set MRF absorbs it.
    relaxed[16 * 32 + 6] = 1;
    let stroke_mask = vec![false; buf.len()];
    let params = resolve_params(ColorMode::Logo, DetailLevel::Med, None);
    relax_labels_mrf(&buf, &pal, &mut relaxed, &stroke_mask, &params);
    assert_eq!(relaxed[16 * 32 + 6], 0);
}
