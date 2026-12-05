use std::path::PathBuf;
use std::process::Command;

use kurva_color::{quantize_rgba, QuantizeOptions};
use kurva_svg::RenderOptions;

#[test]
fn transparent_logo_with_hollow_counter_omits_underlay_rect_end_to_end() {
    let (w, h) = (32_usize, 32_usize);
    let mut rgba = vec![0_u8; w * h * 4];
    for y in 4..28 {
        for x in 4..28 {
            let in_hole = (12..20).contains(&x) && (12..20).contains(&y);
            if in_hole {
                continue;
            }
            let is_border = x == 4 || x == 27 || y == 4 || y == 27;
            let idx = (y * w + x) * 4;
            if is_border {
                rgba[idx..idx + 4].copy_from_slice(&[10, 40, 120, 175]);
            } else {
                rgba[idx..idx + 4].copy_from_slice(&[20, 80, 220, 255]);
            }
        }
    }

    let qres = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize_rgba");
    assert!(qres.diagnostics.has_transparency);
    assert_eq!(qres.raster.palette.len(), 1);

    let contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)
        .expect("extract_contours_with_rgba");
    assert_eq!(
        contours.len(),
        2,
        "expected 1 outer shell and 1 transparent hole"
    );

    let polylines = kurva_poly::simplify_contours(
        &contours,
        qres.auto_tuning.epsilon,
        qres.auto_tuning.corner_threshold,
    )
    .expect("simplify");
    let paths = kurva_fit::fit_polylines(&polylines, qres.auto_tuning.error_threshold)
        .expect("fit_polylines");
    let svg = kurva_svg::render_svg_with_options(
        &paths,
        &qres.raster.palette,
        w,
        h,
        RenderOptions {
            scale: qres.auto_tuning.precision,
            allow_underlay: !qres.diagnostics.has_transparency,
        },
    )
    .expect("render_svg_with_options");

    assert!(
        !svg.contains("<rect "),
        "transparent SVG must not emit opaque underlay rect"
    );
    assert!(svg.contains("<path "));
}

#[test]
fn cli_auto_mode_processes_transparent_and_aa_png_without_manual_flags() {
    let dir: PathBuf = std::env::temp_dir().join(format!("kurva-auto-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let input = dir.join("logo_alpha.png");
    let output = dir.join("logo_alpha.svg");

    let mut img = image::RgbaImage::new(36, 36);
    for (x, y, px) in img.enumerate_pixels_mut() {
        if (6..30).contains(&x) && (6..30).contains(&y) {
            if (x == 6 || x == 29) && (6..30).contains(&y) {
                *px = image::Rgba([180, 20, 30, 180]);
            } else {
                *px = image::Rgba([220, 25, 35, 255]);
            }
        } else {
            *px = image::Rgba([0, 0, 0, 0]);
        }
    }
    img.save(&input).expect("save png");

    let out = Command::new(env!("CARGO_BIN_EXE_kurva"))
        .args([
            "-v",
            "-i",
            input.to_str().expect("utf8 input"),
            "-o",
            output.to_str().expect("utf8 output"),
        ])
        .output()
        .expect("run kurva");

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("mode: auto"),
        "expected auto mode log: {stdout}"
    );
    assert!(
        stdout.contains("transparent: true"),
        "expected transparency flag: {stdout}"
    );
    assert!(
        stdout.contains("1 colors"),
        "expected 1 auto-detected color: {stdout}"
    );

    let svg = std::fs::read_to_string(&output).expect("read svg");
    assert!(!svg.contains("<rect "));
    assert!(svg.contains("<path "));
}
