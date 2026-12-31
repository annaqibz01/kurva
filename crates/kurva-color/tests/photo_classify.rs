//! Unit tests for local continuous-tone tile photo classification.

use kurva_color::colorspace::WorkingBuffer;
use kurva_color::diagnostics::analyze_image;
use kurva_color::diagnostics_photo::measure_local_photo_tile_ratio;
use kurva_types::{ColorMode, DetailLevel};

#[test]
fn flat_two_color_logo_has_zero_photo_tile_ratio() {
    let mut img = image::RgbaImage::new(128, 128);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let color = if (x / 32 + y / 32) % 2 == 0 {
            [20, 40, 80, 255]
        } else {
            [245, 245, 245, 255]
        };
        *px = image::Rgba(color);
    }
    let buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    assert_eq!(measure_local_photo_tile_ratio(&buf), 0.0);
    let analysis = analyze_image(&buf, ColorMode::Auto, DetailLevel::Med);
    assert_eq!(analysis.diagnostics.detected_mode, ColorMode::Logo);
}

#[test]
fn portrait_like_patch_on_flat_backdrop_detects_as_photo() {
    let mut img = image::RgbaImage::new(256, 256);
    for (x, y, px) in img.enumerate_pixels_mut() {
        if (80..176).contains(&x) && (80..176).contains(&y) {
            let fx = (x - 80) as f32 / 96.0;
            let fy = (y - 80) as f32 / 96.0;
            let r = (130.0 + 100.0 * fx + 20.0 * (fy * std::f32::consts::TAU).sin())
                .clamp(0.0, 255.0) as u8;
            let g = (90.0 + 95.0 * fy + 18.0 * (fx * std::f32::consts::TAU).cos()).clamp(0.0, 255.0)
                as u8;
            let b = (75.0 + 80.0 * (1.0 - fx) + 15.0 * (fy * 4.0).cos()).clamp(0.0, 255.0) as u8;
            *px = image::Rgba([r, g, b, 255]);
        } else {
            // Flat studio backdrop dominating ~86% of total area.
            *px = image::Rgba([24, 62, 48, 255]);
        }
    }
    let buf = WorkingBuffer::from_rgba(&img).expect("buffer");
    let ratio = measure_local_photo_tile_ratio(&buf);
    assert!(
        ratio >= 0.04,
        "expected photo tile ratio >= 0.04, got {ratio}"
    );
    let analysis = analyze_image(&buf, ColorMode::Auto, DetailLevel::Med);
    assert_eq!(analysis.diagnostics.detected_mode, ColorMode::Photo);
}
