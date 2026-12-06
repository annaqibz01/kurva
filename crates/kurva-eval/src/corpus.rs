//! Deterministic 8-category, 48-case procedural Golden Corpus generator.

use crate::corpus_jpeg::apply_jpeg_artifacts;
use crate::corpus_shapes::{
    fill_circle_aa, fill_round_rect_aa, fill_star_aa, stroke_segment_aa, SplitMix64,
};
use crate::RgbaImage;

/// Eight benchmark categories covering Kurva's target visual domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CorpusCategory {
    TransparentRgbaLogos,
    SmallTypography1px,
    NoisyJpegArtifacts,
    PrecisionGeometry,
    PixelArt,
    LineArtUnevenScan,
    SmoothGradients,
    Stress2048,
}

impl CorpusCategory {
    pub const ALL: [Self; 8] = [
        Self::TransparentRgbaLogos,
        Self::SmallTypography1px,
        Self::NoisyJpegArtifacts,
        Self::PrecisionGeometry,
        Self::PixelArt,
        Self::LineArtUnevenScan,
        Self::SmoothGradients,
        Self::Stress2048,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::TransparentRgbaLogos => "transparent_rgba_logos",
            Self::SmallTypography1px => "small_typography_1px",
            Self::NoisyJpegArtifacts => "noisy_jpeg_artifacts",
            Self::PrecisionGeometry => "precision_geometry",
            Self::PixelArt => "pixel_art",
            Self::LineArtUnevenScan => "line_art_uneven_scan",
            Self::SmoothGradients => "smooth_gradients",
            Self::Stress2048 => "stress_2048",
        }
    }
}

/// Single deterministic benchmark image in the Golden Corpus.
#[derive(Debug, Clone)]
pub struct CorpusCase {
    pub id: String,
    pub category: CorpusCategory,
    pub image: RgbaImage,
}

/// Generates the Golden Corpus (`8` cases in `--quick` mode, `48` cases in full mode).
pub fn generate_corpus(quick: bool) -> Vec<CorpusCase> {
    let variants = if quick { 1 } else { 6 };
    let mut cases = Vec::with_capacity(CorpusCategory::ALL.len() * variants);
    for &cat in &CorpusCategory::ALL {
        for v in 0..variants {
            cases.push(CorpusCase {
                id: format!("{}_v{}", cat.name(), v + 1),
                category: cat,
                image: build_case(cat, v),
            });
        }
    }
    cases
}

fn build_case(cat: CorpusCategory, variant: usize) -> RgbaImage {
    let mut rng = SplitMix64::new(0x4B55_5256_4100_0000_u64 ^ ((cat as u64) << 8) ^ variant as u64);
    match cat {
        CorpusCategory::TransparentRgbaLogos => gen_transparent_logo(variant, &mut rng),
        CorpusCategory::SmallTypography1px => gen_small_typography(variant),
        CorpusCategory::NoisyJpegArtifacts => gen_noisy_jpeg(variant, &mut rng),
        CorpusCategory::PrecisionGeometry => gen_precision_geometry(variant),
        CorpusCategory::PixelArt => gen_pixel_art(variant),
        CorpusCategory::LineArtUnevenScan => gen_line_art_scan(variant, &mut rng),
        CorpusCategory::SmoothGradients => gen_smooth_gradients(variant),
        CorpusCategory::Stress2048 => gen_stress_2048(variant),
    }
}

fn gen_transparent_logo(variant: usize, rng: &mut SplitMix64) -> RgbaImage {
    let mut img = RgbaImage::filled(256, 256, [0, 0, 0, 0]).unwrap_or_else(|_| unreachable!());
    let palettes: [[u8; 4]; 3] = [
        [24 + (variant as u8 * 25), 90, 210, 255],
        [230, 75 + (variant as u8 * 20), 60, 255],
        [255, 255, 255, 255],
    ];
    let r = 82.0 + (rng.next_f64() * 14.0);
    fill_circle_aa(&mut img, 128.0, 128.0, r, palettes[0]);
    fill_round_rect_aa(&mut img, 64.0, 88.0, 128.0, 80.0, 18.0, palettes[1]);
    // Transparent cutout in center
    for y in 108..148 {
        for x in 108..148 {
            let d = (x as f64 + 0.5 - 128.0).hypot(y as f64 + 0.5 - 128.0) - 18.0;
            if d < 0.0 {
                img.set_pixel(x, y, [0, 0, 0, 0]);
            }
        }
    }
    fill_star_aa(
        &mut img,
        128.0,
        128.0,
        16.0,
        7.0,
        5 + (variant % 3),
        palettes[2],
    );
    img
}

fn gen_small_typography(variant: usize) -> RgbaImage {
    let mut img =
        RgbaImage::filled(400, 140, [255, 255, 255, 255]).unwrap_or_else(|_| unreachable!());
    let ink = [20, 24, 32, 255];
    let h = 7.0 + (variant as f64 * 1.3);
    let y0 = 30.0 + (variant as f64 * 4.0);
    for col in 0..10 {
        let x = 24.0 + col as f64 * 34.0;
        // 1-px vertical stem + diagonal + curved bowl
        stroke_segment_aa(&mut img, x, y0, x, y0 + h, 1.0, ink);
        stroke_segment_aa(&mut img, x, y0, x + h * 0.65, y0 + h, 1.0, ink);
        stroke_segment_aa(&mut img, x + h * 0.65, y0, x + h * 0.65, y0 + h, 1.0, ink);
        fill_circle_aa(&mut img, x + h + 6.0, y0 + h * 0.5, h * 0.38, ink);
        fill_circle_aa(
            &mut img,
            x + h + 6.0,
            y0 + h * 0.5,
            (h * 0.38 - 1.1).max(0.5),
            [255, 255, 255, 255],
        );
    }
    img
}

fn gen_noisy_jpeg(variant: usize, rng: &mut SplitMix64) -> RgbaImage {
    let mut img =
        RgbaImage::filled(320, 200, [242, 244, 248, 255]).unwrap_or_else(|_| unreachable!());
    let c1 = [28, 108, 196, 255];
    let c2 = [212, 62, 54, 255];
    fill_round_rect_aa(&mut img, 32.0, 32.0, 120.0, 136.0, 22.0, c1);
    fill_circle_aa(&mut img, 220.0, 100.0, 56.0 + (rng.next_f64() * 8.0), c2);
    stroke_segment_aa(&mut img, 50.0, 160.0, 270.0, 40.0, 5.0, [22, 26, 30, 255]);
    let quality = [40, 65, 80][variant % 3];
    apply_jpeg_artifacts(&mut img, quality);
    img
}

fn gen_precision_geometry(variant: usize) -> RgbaImage {
    let mut img =
        RgbaImage::filled(512, 512, [250, 250, 250, 255]).unwrap_or_else(|_| unreachable!());
    let c1 = [25, 45, 95, 255];
    let c2 = [210, 85, 35, 255];
    let c3 = [35, 145, 95, 255];
    fill_circle_aa(&mut img, 256.0, 256.0, 180.0, c1);
    fill_circle_aa(&mut img, 256.0, 256.0, 130.0, [250, 250, 250, 255]);
    fill_round_rect_aa(&mut img, 176.0, 176.0, 160.0, 160.0, 24.0, c2);
    fill_star_aa(&mut img, 256.0, 256.0, 72.0, 30.0, 5 + (variant % 4), c3);
    // Triple / X junction strokes
    stroke_segment_aa(&mut img, 40.0, 40.0, 140.0, 140.0, 3.0, c1);
    stroke_segment_aa(&mut img, 140.0, 40.0, 40.0, 140.0, 3.0, c1);
    stroke_segment_aa(&mut img, 90.0, 90.0, 90.0, 170.0, 3.0, c2);
    img
}

fn gen_pixel_art(variant: usize) -> RgbaImage {
    let upscaled = variant % 2 == 1;
    let base_w = 64_usize;
    let mut base =
        RgbaImage::filled(base_w, base_w, [32, 34, 48, 255]).unwrap_or_else(|_| unreachable!());
    let colors = [[240, 180, 50, 255], [220, 65, 85, 255], [70, 200, 180, 255]];
    for i in 10..54 {
        base.set_pixel(i, i, colors[0]);
        base.set_pixel(i, 63 - i, colors[1]);
        if i % 2 == (variant % 2) {
            base.set_pixel(i, 32, colors[2]);
        }
    }
    for y in 20..44 {
        for x in 20..44 {
            if (x + y + variant).is_multiple_of(5) {
                base.set_pixel(x, y, colors[2]);
            }
        }
    }
    if !upscaled {
        return base;
    }
    let mut out = RgbaImage::filled(256, 256, [0, 0, 0, 255]).unwrap_or_else(|_| unreachable!());
    for y in 0..256 {
        for x in 0..256 {
            out.set_pixel(x, y, base.get_pixel(x / 4, y / 4));
        }
    }
    out
}

fn gen_line_art_scan(variant: usize, rng: &mut SplitMix64) -> RgbaImage {
    let mut img =
        RgbaImage::filled(384, 384, [240, 240, 236, 255]).unwrap_or_else(|_| unreachable!());
    for y in 0..384 {
        for x in 0..384 {
            let ramp = ((x + y) as f64 / 768.0) * 44.0;
            let grain = (rng.next_f64() - 0.5) * 14.0;
            let v = (242.0 - ramp + grain).round().clamp(160.0, 255.0) as u8;
            img.set_pixel(x, y, [v, v, v.saturating_sub(4), 255]);
        }
    }
    let ink = [28, 30, 34, 255];
    for k in 0..8 {
        let off = (k * 36 + variant * 7) as f64;
        stroke_segment_aa(&mut img, 40.0 + off, 40.0, 340.0, 80.0 + off, 1.5, ink);
    }
    fill_circle_aa(&mut img, 192.0, 192.0, 90.0, ink);
    fill_circle_aa(&mut img, 192.0, 192.0, 87.5, [225, 225, 220, 255]);
    img
}

fn gen_smooth_gradients(variant: usize) -> RgbaImage {
    let mut img =
        RgbaImage::filled(256, 256, [255, 255, 255, 255]).unwrap_or_else(|_| unreachable!());
    for y in 32..224 {
        for x in 32..224 {
            let d = (x as f64 + 0.5 - 128.0).hypot(y as f64 + 0.5 - 128.0);
            if d <= 92.0 {
                let t = if variant.is_multiple_of(2) {
                    (x - 32) as f64 / 192.0
                } else {
                    d / 92.0
                };
                let r = (30.0 + t * 210.0).round() as u8;
                let g = (190.0 - t * 120.0).round() as u8;
                let b = (220.0 - t * 160.0).round() as u8;
                img.set_pixel(x, y, [r, g, b, 255]);
            }
        }
    }
    img
}

fn gen_stress_2048(variant: usize) -> RgbaImage {
    let mut img =
        RgbaImage::filled(2048, 2048, [246, 246, 244, 255]).unwrap_or_else(|_| unreachable!());
    let c1 = [24, 58, 128, 255];
    let c2 = [208, 68, 48, 255];
    let c3 = [36, 148, 98, 255];
    fill_circle_aa(&mut img, 1024.0, 1024.0, 760.0, c1);
    fill_round_rect_aa(&mut img, 520.0, 520.0, 1008.0, 1008.0, 140.0, c2);
    fill_star_aa(
        &mut img,
        1024.0,
        1024.0,
        420.0,
        190.0,
        6 + (variant % 3),
        c3,
    );
    img
}
