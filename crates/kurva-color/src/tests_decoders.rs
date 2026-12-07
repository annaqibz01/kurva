//! Integration tests for WebP, GIF, BMP, and TIFF raster decoding in `kurva-color`.

use std::io::Cursor;

use image::codecs::bmp::BmpEncoder;
use image::codecs::gif::GifEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, Frame, ImageEncoder, RgbaImage};

use crate::{load_and_quantize_image, load_and_quantize_rgba, QuantizeOptions};

fn synthetic_rgba(width: u32, height: u32) -> RgbaImage {
    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let px = if x < width / 2 && y < height / 2 {
                [220, 40, 40, 255]
            } else if x >= width / 2 && y < height / 2 {
                [40, 180, 70, 255]
            } else if x < width / 2 {
                [40, 80, 220, 255]
            } else {
                [240, 220, 50, 255]
            };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    img
}

#[test]
fn decodes_webp_bmp_tiff_and_gif_end_to_end() {
    let rgba = synthetic_rgba(16, 16);
    let rgb = image::DynamicImage::ImageRgba8(rgba.clone()).into_rgb8();

    // WebP
    let mut webp_buf = Vec::new();
    WebPEncoder::new_lossless(&mut webp_buf)
        .write_image(rgba.as_raw(), 16, 16, ColorType::Rgba8.into())
        .expect("encode webp");
    let webp_res = load_and_quantize_rgba(&webp_buf, QuantizeOptions::default()).expect("webp");
    assert_eq!((webp_res.raster.width, webp_res.raster.height), (16, 16));

    // BMP
    let mut bmp_buf = Vec::new();
    BmpEncoder::new(&mut bmp_buf)
        .write_image(rgb.as_raw(), 16, 16, ColorType::Rgb8.into())
        .expect("encode bmp");
    let bmp_raster = load_and_quantize_image(&bmp_buf, 8).expect("bmp");
    assert_eq!((bmp_raster.width, bmp_raster.height), (16, 16));

    // TIFF
    let mut tiff_buf = Vec::new();
    TiffEncoder::new(Cursor::new(&mut tiff_buf))
        .write_image(rgb.as_raw(), 16, 16, ColorType::Rgb8.into())
        .expect("encode tiff");
    let tiff_raster = load_and_quantize_image(&tiff_buf, 8).expect("tiff");
    assert_eq!((tiff_raster.width, tiff_raster.height), (16, 16));

    // GIF
    let mut gif_buf = Vec::new();
    {
        let mut encoder = GifEncoder::new(&mut gif_buf);
        encoder.encode_frame(Frame::new(rgba)).expect("encode gif");
    }
    let gif_res = load_and_quantize_rgba(&gif_buf, QuantizeOptions::default()).expect("gif");
    assert_eq!((gif_res.raster.width, gif_res.raster.height), (16, 16));
}
