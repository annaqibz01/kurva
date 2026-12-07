use std::process::Command;

use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder, RgbaImage};

fn sample_png() -> Vec<u8> {
    let mut img = RgbaImage::new(24, 24);
    for y in 0..24 {
        for x in 0..24 {
            let px = if (4..20).contains(&x) && (4..20).contains(&y) {
                [220, 50, 50, 255]
            } else {
                [245, 245, 245, 255]
            };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    let mut buf = Vec::new();
    PngEncoder::new(&mut buf)
        .write_image(img.as_raw(), 24, 24, ColorType::Rgba8.into())
        .unwrap();
    buf
}

#[test]
fn cli_exports_dxf_pdf_eps_via_extension_and_explicit_flag() {
    let tmp = std::env::temp_dir().join("kurva_cli_5c_test");
    let _ = std::fs::create_dir_all(&tmp);
    let in_path = tmp.join("input.png");
    std::fs::write(&in_path, sample_png()).unwrap();

    // Auto-detected .dxf
    let dxf_path = tmp.join("out.dxf");
    let status = Command::new(env!("CARGO_BIN_EXE_kurva"))
        .args([
            "-i",
            in_path.to_str().unwrap(),
            "-o",
            dxf_path.to_str().unwrap(),
            "-q",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let dxf = std::fs::read_to_string(&dxf_path).unwrap();
    assert!(dxf.contains("ENTITIES") && dxf.ends_with("0\nEOF\n"));

    // Auto-detected .pdf
    let pdf_path = tmp.join("out.pdf");
    let status = Command::new(env!("CARGO_BIN_EXE_kurva"))
        .args([
            "-i",
            in_path.to_str().unwrap(),
            "-o",
            pdf_path.to_str().unwrap(),
            "-q",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let pdf = std::fs::read(&pdf_path).unwrap();
    assert!(pdf.starts_with(b"%PDF-1.4\n") && pdf.ends_with(b"%%EOF\n"));

    // Explicit --format eps
    let eps_path = tmp.join("out.eps");
    let status = Command::new(env!("CARGO_BIN_EXE_kurva"))
        .args([
            "-i",
            in_path.to_str().unwrap(),
            "-o",
            eps_path.to_str().unwrap(),
            "--format",
            "eps",
            "-q",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let eps = std::fs::read_to_string(&eps_path).unwrap();
    assert!(eps.contains("%%BoundingBox: 0 0 24 24") && eps.ends_with("%%EOF\n"));

    let _ = std::fs::remove_dir_all(&tmp);
}
