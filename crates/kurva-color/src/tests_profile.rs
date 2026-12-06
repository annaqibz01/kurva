use crate::{
    detect_integer_upscale, downsample_indexed_raster, quantize_rgba, ArtworkProfile,
    QuantizeOptions,
};
use kurva_types::{ColorRgb, IndexedRaster};

#[test]
fn detects_2x_and_4x_integer_upscaled_pixel_art() {
    let mut rgb_2x = vec![30u8; 64 * 64 * 3];
    for by in 0..32 {
        for bx in 0..32 {
            let color = if (bx + by) % 3 == 0 {
                [240, 180, 50]
            } else {
                [30, 34, 48]
            };
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((by * 2 + dy) * 64 + (bx * 2 + dx)) * 3;
                    rgb_2x[idx..idx + 3].copy_from_slice(&color);
                }
            }
        }
    }
    assert_eq!(detect_integer_upscale(&rgb_2x, 64, 64), Some(2));

    let mut rgba_4x = vec![0u8; 128 * 128 * 4];
    for by in 0..32 {
        for bx in 0..32 {
            let c = if bx == by {
                [220, 65, 85, 255]
            } else {
                [32, 34, 48, 255]
            };
            for dy in 0..4 {
                for dx in 0..4 {
                    let idx = ((by * 4 + dy) * 128 + (bx * 4 + dx)) * 4;
                    rgba_4x[idx..idx + 4].copy_from_slice(&c);
                }
            }
        }
    }
    let qres = quantize_rgba(&rgba_4x, 128, 128, QuantizeOptions::default()).expect("quantize");
    assert_eq!(qres.diagnostics.profile, ArtworkProfile::PixelArt);
    assert_eq!(qres.diagnostics.pixel_upscale_factor, 4);

    let down = downsample_indexed_raster(&qres.raster, 4);
    assert_eq!(down.width, 32);
    assert_eq!(down.height, 32);
}

#[test]
fn classifies_smooth_gradient_artwork() {
    let (w, h) = (256, 256);
    let mut rgba = vec![255u8; w * h * 4];
    for y in 24..232 {
        for x in 24..232 {
            let t = (x - 24) as f64 / 208.0;
            let idx = (y * w + x) * 4;
            rgba[idx] = (30.0 + t * 210.0).round() as u8;
            rgba[idx + 1] = (90.0 + (1.0 - t) * 120.0).round() as u8;
            rgba[idx + 2] = 200;
        }
    }
    let qres = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize");
    assert_eq!(qres.diagnostics.profile, ArtworkProfile::GradientArtwork);
}

#[test]
fn downsample_preserves_palette() {
    let pal = vec![ColorRgb::new(0, 0, 0), ColorRgb::new(255, 255, 255)];
    let indices = vec![0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0];
    let raster = IndexedRaster::new(4, 4, pal.clone(), indices).expect("raster");
    let down = downsample_indexed_raster(&raster, 2);
    assert_eq!(down.width, 2);
    assert_eq!(down.height, 2);
    assert_eq!(down.palette, pal);
    assert_eq!(down.indices, vec![0, 1, 1, 0]);
}
