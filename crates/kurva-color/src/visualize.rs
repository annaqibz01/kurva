//! 5-panel diagnostic PNG contact sheet renderer (zero external font dependencies).

use image::{Rgba, RgbaImage};
use kurva_types::{ColorRgb, IndexedRaster, TRANSPARENT_INDEX};

use crate::colorspace::srgb_to_oklab;
use crate::error::ColorError;
use crate::island_cleanup::extract_components;
use crate::metrics::reconstruct_rgb;

const HEADER_H: u32 = 16;
const SEP_W: u32 = 2;

/// Render a 5-panel diagnostic PNG contact sheet:
/// `ORIGINAL | RECON | LABELS | ERROR DE | EDGES`.
pub fn render_contact_sheet(
    original: &RgbaImage,
    raster: &IndexedRaster,
) -> Result<RgbaImage, ColorError> {
    let w = raster.width;
    let h = raster.height;
    let total_w = w
        .checked_mul(5)
        .and_then(|v| v.checked_add(SEP_W * 4))
        .ok_or(ColorError::DimensionOverflow {
            width: w,
            height: h,
        })?;
    let total_h = h
        .checked_add(HEADER_H)
        .ok_or(ColorError::DimensionOverflow {
            width: w,
            height: h,
        })?;

    let mut canvas = RgbaImage::from_pixel(total_w, total_h, Rgba([26, 28, 34, 255]));
    let titles = ["ORIGINAL", "RECON", "LABELS", "ERROR DE", "EDGES"];
    for (p, title) in titles.iter().enumerate() {
        let ox = p as u32 * (w + SEP_W);
        draw_text(&mut canvas, ox + 4, 4, title, Rgba([225, 230, 240, 255]));
    }

    let recon = reconstruct_rgb(raster);
    let region_colors = build_region_false_colors(raster);
    let unmix_mask = build_unmix_mask(raster);

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let orig_px = original.get_pixel(x, y).0;
            let orig_rgb = ColorRgb::new(orig_px[0], orig_px[1], orig_px[2]);
            let bg = checker_bg(x, y);

            // Panel 0: Original over checkerboard.
            let p0 = composite_on_bg(orig_rgb, orig_px[3], bg);
            canvas.put_pixel(x, HEADER_H + y, p0);

            // Panel 1: Reconstruction with unmix + continuous alpha over checkerboard.
            let alpha_rec = if !raster.alpha_map.is_empty() {
                raster.alpha_map[idx]
            } else if raster.indices[idx] == TRANSPARENT_INDEX {
                0
            } else {
                255
            };
            let p1 = composite_on_bg(recon[idx], alpha_rec, bg);
            canvas.put_pixel(w + SEP_W + x, HEADER_H + y, p1);

            // Panel 2: False-color connected-component label map.
            let p2 = region_colors[idx];
            canvas.put_pixel((w + SEP_W) * 2 + x, HEADER_H + y, p2);

            // Panel 3: Perceptual Oklab Delta-E error heatmap.
            let p3 = if orig_px[3] == 0 {
                Rgba([18, 20, 26, 255])
            } else {
                let de = srgb_to_oklab(orig_rgb).dist(srgb_to_oklab(recon[idx]));
                error_heatmap((de / 0.18).clamp(0.0, 1.0))
            };
            canvas.put_pixel((w + SEP_W) * 3 + x, HEADER_H + y, p3);

            // Panel 4: Grayscale base with label boundaries and unmix samples highlighted.
            let luma = (0.299 * orig_px[0] as f32
                + 0.587 * orig_px[1] as f32
                + 0.114 * orig_px[2] as f32) as u8;
            let p4 = if is_boundary(
                x as usize,
                y as usize,
                w as usize,
                h as usize,
                &raster.indices,
            ) {
                if unmix_mask[idx] {
                    Rgba([0, 235, 255, 255])
                } else {
                    Rgba([255, 80, 120, 255])
                }
            } else {
                let g = (luma as u16 * 2 / 3) as u8;
                Rgba([g, g, g, 255])
            };
            canvas.put_pixel((w + SEP_W) * 4 + x, HEADER_H + y, p4);
        }
    }

    draw_gradient_boxes(&mut canvas, (w + SEP_W) * 4, HEADER_H, raster);
    Ok(canvas)
}

fn build_region_false_colors(raster: &IndexedRaster) -> Vec<Rgba<u8>> {
    let mut colors = vec![Rgba([20, 22, 28, 255]); raster.indices.len()];
    let regions = extract_components(raster.width, raster.height, &raster.indices);
    for comp in regions {
        let hue = (comp.id as f32 * 137.508) % 360.0;
        let sat = 0.68 + ((comp.id % 3) as f32) * 0.10;
        let val = 0.72 + ((comp.id % 2) as f32) * 0.18;
        let rgb = hsv_to_rgba(hue, sat.min(1.0), val.min(1.0));
        for p in comp.pixels {
            colors[p] = rgb;
        }
    }
    colors
}

fn build_unmix_mask(raster: &IndexedRaster) -> Vec<bool> {
    let mut mask = vec![false; raster.indices.len()];
    let w = raster.width as usize;
    for s in &raster.unmix_samples {
        let pos = s.y as usize * w + s.x as usize;
        if pos < mask.len() {
            mask[pos] = true;
        }
    }
    mask
}

#[inline]
fn is_boundary(x: usize, y: usize, w: usize, h: usize, indices: &[u8]) -> bool {
    let cur = indices[y * w + x];
    (x > 0 && indices[y * w + x - 1] != cur)
        || (x + 1 < w && indices[y * w + x + 1] != cur)
        || (y > 0 && indices[(y - 1) * w + x] != cur)
        || (y + 1 < h && indices[(y + 1) * w + x] != cur)
}

fn draw_gradient_boxes(canvas: &mut RgbaImage, ox: u32, oy: u32, raster: &IndexedRaster) {
    let lime = Rgba([120, 255, 80, 255]);
    for cand in &raster.gradient_candidates {
        let [x0, y0, x1, y1] = cand.bbox;
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let max_x = x1.saturating_sub(1).min(raster.width - 1);
        let max_y = y1.saturating_sub(1).min(raster.height - 1);
        for x in x0..=max_x {
            canvas.put_pixel(ox + x, oy + y0, lime);
            canvas.put_pixel(ox + x, oy + max_y, lime);
        }
        for y in y0..=max_y {
            canvas.put_pixel(ox + x0, oy + y, lime);
            canvas.put_pixel(ox + max_x, oy + y, lime);
        }
    }
}

#[inline]
fn checker_bg(x: u32, y: u32) -> ColorRgb {
    if ((x / 8) + (y / 8)).is_multiple_of(2) {
        ColorRgb::new(210, 214, 220)
    } else {
        ColorRgb::new(168, 174, 184)
    }
}

#[inline]
fn composite_on_bg(fg: ColorRgb, alpha: u8, bg: ColorRgb) -> Rgba<u8> {
    let a = alpha as f32 / 255.0;
    let r = (fg.r as f32 * a + bg.r as f32 * (1.0 - a)).round() as u8;
    let g = (fg.g as f32 * a + bg.g as f32 * (1.0 - a)).round() as u8;
    let b = (fg.b as f32 * a + bg.b as f32 * (1.0 - a)).round() as u8;
    Rgba([r, g, b, 255])
}

#[inline]
fn error_heatmap(t: f32) -> Rgba<u8> {
    let r = ((t * 2.2 - 0.5).clamp(0.0, 1.0) * 255.0) as u8;
    let g = ((1.0 - (t - 0.55).abs() * 2.4).clamp(0.0, 1.0) * 255.0) as u8;
    let b = ((1.0 - t * 2.0).clamp(0.0, 1.0) * 255.0) as u8;
    Rgba([r, g, b, 255])
}

fn hsv_to_rgba(h: f32, s: f32, v: f32) -> Rgba<u8> {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match (h as u32) / 60 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Rgba([
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
        255,
    ])
}

fn draw_text(canvas: &mut RgbaImage, x0: u32, y0: u32, text: &str, color: Rgba<u8>) {
    let mut cx = x0;
    for ch in text.bytes() {
        let glyph = glyph_5x7(ch);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let px = cx + col;
                    let py = y0 + row as u32;
                    if px < canvas.width() && py < canvas.height() {
                        canvas.put_pixel(px, py, color);
                    }
                }
            }
        }
        cx += 6;
    }
}

fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        _ => [0; 7],
    }
}
