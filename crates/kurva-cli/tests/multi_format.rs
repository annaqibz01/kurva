use std::io::Cursor;
use std::process::Command;

use image::codecs::bmp::BmpEncoder;
use image::codecs::gif::GifEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, Frame, ImageEncoder, RgbaImage};

fn sample_rgba() -> RgbaImage {
    let mut img = RgbaImage::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            let px = if x < 8 {
                [200, 40, 40, 255]
            } else {
                [40, 80, 200, 255]
            };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    img
}

#[test]
fn cli_vectorizes_webp_bmp_tiff_and_gif() {
    let rgba = sample_rgba();
    let rgb = image::DynamicImage::ImageRgba8(rgba.clone()).into_rgb8();
    let tmp = std::env::temp_dir().join("kurva_cli_5b_test");
    let _ = std::fs::create_dir_all(&tmp);

    let mut webp = Vec::new();
    WebPEncoder::new_lossless(&mut webp)
        .write_image(rgba.as_raw(), 16, 16, ColorType::Rgba8.into())
        .unwrap();
    let mut bmp = Vec::new();
    BmpEncoder::new(&mut bmp)
        .write_image(rgb.as_raw(), 16, 16, ColorType::Rgb8.into())
        .unwrap();
    let mut tiff = Vec::new();
    TiffEncoder::new(Cursor::new(&mut tiff))
        .write_image(rgb.as_raw(), 16, 16, ColorType::Rgb8.into())
        .unwrap();
    let mut gif = Vec::new();
    {
        let mut enc = GifEncoder::new(&mut gif);
        enc.encode_frame(Frame::new(rgba)).unwrap();
    }

    for (ext, bytes) in [("webp", webp), ("bmp", bmp), ("tiff", tiff), ("gif", gif)] {
        let in_path = tmp.join(format!("sample.{ext}"));
        let out_path = tmp.join(format!("sample_{ext}.svg"));
        std::fs::write(&in_path, bytes).unwrap();
        let status = Command::new(env!("CARGO_BIN_EXE_kurva"))
            .args([
                "-i",
                in_path.to_str().unwrap(),
                "-o",
                out_path.to_str().unwrap(),
                "-q",
            ])
            .status()
            .expect("run kurva");
        assert!(status.success(), "kurva failed on {ext}");
        let svg = std::fs::read_to_string(&out_path).unwrap();
        assert!(svg.contains("<svg"), "invalid svg for {ext}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
