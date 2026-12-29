//! Deterministic synthetic image corpus generator for visual and quantitative validation.

use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, Rgba, RgbaImage};

use crate::error::ColorError;

/// Named synthetic test case pairing an image with its expected use category.
pub struct CorpusSample {
    /// Short identifier used for filenames and reports.
    pub name: &'static str,
    /// Generated RGBA image.
    pub image: RgbaImage,
}

/// Generate the standard synthetic corpus including clean PNGs, RGBA, gradients, and JPEGs.
pub fn generate_corpus() -> Result<Vec<CorpusSample>, ColorError> {
    let logo = make_clean_logo(192, 192);
    let logo_q15 = roundtrip_jpeg(&logo, 15)?;
    let logo_q30 = roundtrip_jpeg(&logo, 30)?;
    let logo_q50 = roundtrip_jpeg(&logo, 50)?;
    let logo_aa = make_aa_logo(192, 192);
    let logo_aa_q25 = roundtrip_jpeg(&logo_aa, 25)?;
    let rgba_logo = make_rgba_transparent_logo(192, 192);
    let thin_stroke = make_thin_stroke_card(192, 192);
    let gradient = make_smooth_gradient(192, 192);
    let photo = make_synthetic_photo(192, 192);
    let photo_q20 = roundtrip_jpeg(&photo, 20)?;
    let logo_q10 = roundtrip_jpeg(&logo, 10)?;
    let multi_q20 = roundtrip_jpeg(&make_multicolor_logo(192, 192), 20)?;
    let curves_q25 = roundtrip_jpeg(&make_thin_curves(192, 192), 25)?;

    Ok(vec![
        CorpusSample {
            name: "01_clean_logo_png",
            image: logo,
        },
        CorpusSample {
            name: "02_logo_jpeg_q15",
            image: logo_q15,
        },
        CorpusSample {
            name: "03_logo_jpeg_q30",
            image: logo_q30,
        },
        CorpusSample {
            name: "04_logo_jpeg_q50",
            image: logo_q50,
        },
        CorpusSample {
            name: "05_logo_aa_png",
            image: logo_aa,
        },
        CorpusSample {
            name: "06_logo_aa_jpeg_q25",
            image: logo_aa_q25,
        },
        CorpusSample {
            name: "07_rgba_transparent_shadow",
            image: rgba_logo,
        },
        CorpusSample {
            name: "08_thin_strokes",
            image: thin_stroke,
        },
        CorpusSample {
            name: "09_smooth_gradient",
            image: gradient,
        },
        CorpusSample {
            name: "10_synthetic_photo_png",
            image: photo,
        },
        CorpusSample {
            name: "11_synthetic_photo_jpeg_q20",
            image: photo_q20,
        },
        CorpusSample {
            name: "12_logo_jpeg_q10",
            image: logo_q10,
        },
        CorpusSample {
            name: "13_multicolor_logo_q20",
            image: multi_q20,
        },
        CorpusSample {
            name: "14_thin_curves_q25",
            image: curves_q25,
        },
    ])
}

/// Encode and decode an RGBA image through JPEG at the given quality factor (`1..=100`).
pub fn roundtrip_jpeg(img: &RgbaImage, quality: u8) -> Result<RgbaImage, ColorError> {
    let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut bytes = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut bytes, quality);
    enc.encode_image(&DynamicImage::ImageRgb8(rgb))?;
    let decoded = image::load_from_memory(&bytes)?;
    Ok(decoded.to_rgba8())
}

/// Crisp flat geometric logo with 4 solid colors and a small high-contrast accent dot.
pub fn make_clean_logo(w: u32, h: u32) -> RgbaImage {
    let bg = Rgba([248, 249, 252, 255]);
    let navy = Rgba([20, 38, 72, 255]);
    let crimson = Rgba([220, 48, 62, 255]);
    let gold = Rgba([242, 182, 42, 255]);
    let mut img = RgbaImage::from_pixel(w, h, bg);

    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r = (dx * dx + dy * dy).sqrt();
            if r < w as f32 * 0.36 {
                img.put_pixel(x, y, navy);
            }
            if x > w / 3 && x < w * 2 / 3 && y > h * 5 / 12 && y < h * 7 / 12 {
                img.put_pixel(x, y, crimson);
            }
            let ax = x as f32 - w as f32 * 0.72;
            let ay = y as f32 - h as f32 * 0.28;
            if (ax * ax + ay * ay).sqrt() < 8.0 {
                img.put_pixel(x, y, gold);
            }
        }
    }
    img
}

/// Anti-aliased geometric circle and diagonal bar over a solid background.
pub fn make_aa_logo(w: u32, h: u32) -> RgbaImage {
    let bg = [245.0f32, 246.0, 250.0];
    let fg = [22.0f32, 98.0, 204.0];
    let bar = [232.0f32, 74.0, 56.0];
    let mut img = RgbaImage::new(w, h);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let rad = w as f32 * 0.34;

    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt() - rad;
            let t_circle = (0.5 - d).clamp(0.0, 1.0);
            let mut rgb = [
                bg[0] + (fg[0] - bg[0]) * t_circle,
                bg[1] + (fg[1] - bg[1]) * t_circle,
                bg[2] + (fg[2] - bg[2]) * t_circle,
            ];
            let d_bar = (dx - dy).abs() * std::f32::consts::FRAC_1_SQRT_2 - 12.0;
            let t_bar = (0.5 - d_bar).clamp(0.0, 1.0);
            rgb[0] += (bar[0] - rgb[0]) * t_bar;
            rgb[1] += (bar[1] - rgb[1]) * t_bar;
            rgb[2] += (bar[2] - rgb[2]) * t_bar;
            img.put_pixel(x, y, Rgba([rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255]));
        }
    }
    img
}

/// RGBA badge over full transparency with a smooth semi-transparent drop shadow.
pub fn make_rgba_transparent_logo(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 0]));
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.46;
    let rad = w as f32 * 0.28;

    for y in 0..h {
        for x in 0..w {
            let sdx = x as f32 - (cx + 8.0);
            let sdy = y as f32 - (cy + 14.0);
            let sd = (sdx * sdx + sdy * sdy).sqrt();
            if sd < rad + 18.0 {
                let falloff = ((rad + 18.0 - sd) / 24.0).clamp(0.0, 1.0);
                let sa = (falloff * falloff * 120.0) as u8;
                img.put_pixel(x, y, Rgba([10, 16, 28, sa]));
            }
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt() - rad;
            if d < 1.0 {
                let cov = (0.5 - d).clamp(0.0, 1.0);
                let a = (cov * 255.0) as u8;
                img.put_pixel(x, y, Rgba([28, 162, 138, a]));
            }
        }
    }
    img
}

/// High-contrast 1-2 px horizontal, vertical, and diagonal strokes resembling fine text.
pub fn make_thin_stroke_card(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let ink = Rgba([18, 22, 30, 255]);
    for y in (24..h - 24).step_by(24) {
        for x in 24..(w - 24) {
            img.put_pixel(x, y, ink);
            img.put_pixel(x, y + 1, ink);
        }
    }
    for x in (32..w - 32).step_by(32) {
        for y in 24..(h - 24) {
            img.put_pixel(x, y, ink);
        }
    }
    img
}

/// Smooth diagonal linear gradient suitable for gradient candidate detection.
pub fn make_smooth_gradient(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let t = ((x as f32 / w as f32) * 0.65 + (y as f32 / h as f32) * 0.35).clamp(0.0, 1.0);
            let r = (24.0 + 215.0 * t) as u8;
            let g = (62.0 + 132.0 * t) as u8;
            let b = (196.0 - 110.0 * t) as u8;
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    img
}

/// Continuous multi-tone synthetic scene mimicking photographic complexity.
pub fn make_synthetic_photo(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        let ny = y as f32 / h as f32;
        for x in 0..w {
            let nx = x as f32 / w as f32;
            let sky = 1.0 - ny;
            let wave = (nx * 9.0).sin() * 0.06 + (ny * 7.0).cos() * 0.05;
            let r = ((40.0 + 185.0 * nx + 35.0 * wave) * (0.55 + 0.45 * sky)).clamp(0.0, 255.0);
            let g = ((75.0 + 140.0 * sky + 45.0 * (nx * 6.0).cos()) * 0.95).clamp(0.0, 255.0);
            let b = (95.0 + 145.0 * sky - 65.0 * nx).clamp(0.0, 255.0);
            img.put_pixel(x, y, Rgba([r as u8, g as u8, b as u8, 255]));
        }
    }
    img
}

/// 6-color overlapping geometric emblem with tight curved intersections.
pub fn make_multicolor_logo(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([246, 247, 250, 255]));
    let shapes = [
        (0.38f32, 0.38f32, 0.24f32, Rgba([218, 48, 60, 255])),
        (0.62f32, 0.38f32, 0.24f32, Rgba([24, 108, 208, 255])),
        (0.50f32, 0.62f32, 0.24f32, Rgba([28, 168, 112, 255])),
        (0.50f32, 0.46f32, 0.11f32, Rgba([244, 184, 34, 255])),
        (0.50f32, 0.46f32, 0.05f32, Rgba([24, 32, 48, 255])),
    ];
    for y in 0..h {
        for x in 0..w {
            let nx = x as f32 / w as f32;
            let ny = y as f32 / h as f32;
            for &(cx, cy, r, col) in &shapes {
                let dx = nx - cx;
                let dy = ny - cy;
                if (dx * dx + dy * dy).sqrt() <= r {
                    img.put_pixel(x, y, col);
                }
            }
        }
    }
    img
}

/// Concentric 2-px circular rings and crisp diagonal hairlines.
pub fn make_thin_curves(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([252, 252, 254, 255]));
    let ink = Rgba([22, 34, 58, 255]);
    let accent = Rgba([212, 56, 72, 255]);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r = (dx * dx + dy * dy).sqrt();
            if (r - 28.0).abs() < 1.3 || (r - 52.0).abs() < 1.3 || (r - 74.0).abs() < 1.3 {
                img.put_pixel(x, y, ink);
            } else if (dx - dy).abs() < 1.2 || (dx + dy).abs() < 1.2 {
                img.put_pixel(x, y, accent);
            }
        }
    }
    img
}
