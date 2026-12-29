//! Permanent real-world JPEG regression tests stored under `fixtures/real/`.

use std::path::Path;

use kurva_color::{evaluate_quality, process_file, ColorConfig};

#[test]
fn real_logo_dignity_studio_is_clean() {
    let path = Path::new("../../fixtures/real/logo_dignity_studio.jpg");
    assert!(path.exists(), "missing fixture: {}", path.display());

    let img = image::open(path)
        .expect("open logo_dignity_studio.jpg")
        .to_rgba8();
    let raster = process_file(path, &ColorConfig::default()).expect("process dignity logo");
    assert!(raster.validate().is_ok());

    let report = evaluate_quality(&img, &raster, 0.0);
    assert_eq!(report.palette_size, 2, "palette={}", report.palette_size);
    assert_eq!(
        report.micro_island_count, 0,
        "islands={}",
        report.micro_island_count
    );
    assert!(
        report.oklab_de_mean < 0.01,
        "dE_mean={}",
        report.oklab_de_mean
    );
    assert!(report.ssim_luma > 0.995, "ssim={}", report.ssim_luma);
}

#[test]
fn real_mascot_1798060646820_is_clean() {
    let path = Path::new("../../fixtures/real/1798060646820.jpg");
    assert!(path.exists(), "missing fixture: {}", path.display());

    let img = image::open(path)
        .expect("open 1798060646820.jpg")
        .to_rgba8();
    let raster = process_file(path, &ColorConfig::default()).expect("process mascot");
    assert!(raster.validate().is_ok());

    let report = evaluate_quality(&img, &raster, 0.0);
    assert_eq!(report.palette_size, 6, "palette={}", report.palette_size);
    assert_eq!(
        report.micro_island_count, 0,
        "islands={}",
        report.micro_island_count
    );
    assert!(
        report.oklab_de_mean < 0.01,
        "dE_mean={}",
        report.oklab_de_mean
    );
    assert!(report.ssim_luma > 0.995, "ssim={}", report.ssim_luma);
}
