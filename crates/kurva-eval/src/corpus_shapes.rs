//! Deterministic procedural raster primitives and degradation filters for the corpus.

use crate::RgbaImage;

/// Deterministic SplitMix64 PRNG for zero-external-asset procedural corpus generation.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

/// Alpha-blends `src` over the pixel at `(x, y)` with coverage `cov` in `[0.0, 1.0]`.
pub fn blend_pixel(img: &mut RgbaImage, x: usize, y: usize, src: [u8; 4], cov: f64) {
    if x >= img.width || y >= img.height || cov <= 0.0 {
        return;
    }
    let a = (src[3] as f64 / 255.0) * cov.clamp(0.0, 1.0);
    let dst = img.get_pixel(x, y);
    let dst_a = dst[3] as f64 / 255.0;
    let out_a = a + dst_a * (1.0 - a);
    if out_a <= 1.0e-9 {
        img.set_pixel(x, y, [0, 0, 0, 0]);
        return;
    }
    let mut out = [0_u8; 4];
    for c in 0..3 {
        let num = src[c] as f64 * a + dst[c] as f64 * dst_a * (1.0 - a);
        out[c] = (num / out_a).round().clamp(0.0, 255.0) as u8;
    }
    out[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    img.set_pixel(x, y, out);
}

/// Draws an anti-aliased filled circle using signed-distance coverage.
pub fn fill_circle_aa(img: &mut RgbaImage, cx: f64, cy: f64, r: f64, color: [u8; 4]) {
    let x0 = ((cx - r - 1.5).floor().max(0.0) as usize).min(img.width);
    let y0 = ((cy - r - 1.5).floor().max(0.0) as usize).min(img.height);
    let x1 = ((cx + r + 1.5).ceil().max(0.0) as usize).min(img.width);
    let y1 = ((cy + r + 1.5).ceil().max(0.0) as usize).min(img.height);
    for y in y0..y1 {
        for x in x0..x1 {
            let d = ((x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy)) - r;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            blend_pixel(img, x, y, color, cov);
        }
    }
}

/// Draws an anti-aliased rounded rectangle.
pub fn fill_round_rect_aa(
    img: &mut RgbaImage,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    rad: f64,
    color: [u8; 4],
) {
    let cx = x + 0.5 * w;
    let cy = y + 0.5 * h;
    let hx = 0.5 * w - rad;
    let hy = 0.5 * h - rad;
    let x0 = ((x - 1.5).floor().max(0.0) as usize).min(img.width);
    let y0 = ((y - 1.5).floor().max(0.0) as usize).min(img.height);
    let x1 = ((x + w + 1.5).ceil().max(0.0) as usize).min(img.width);
    let y1 = ((y + h + 1.5).ceil().max(0.0) as usize).min(img.height);
    for py in y0..y1 {
        for px in x0..x1 {
            let dx = (px as f64 + 0.5 - cx).abs() - hx;
            let dy = (py as f64 + 0.5 - cy).abs() - hy;
            let outside = dx.max(0.0).hypot(dy.max(0.0));
            let inside = dx.max(dy).min(0.0);
            let d = outside + inside - rad;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            blend_pixel(img, px, py, color, cov);
        }
    }
}

/// Draws an anti-aliased line segment of thickness `width_px`.
pub fn stroke_segment_aa(
    img: &mut RgbaImage,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    width_px: f64,
    color: [u8; 4],
) {
    let pad = width_px + 1.5;
    let x0 = ((ax.min(bx) - pad).floor().max(0.0) as usize).min(img.width);
    let y0 = ((ay.min(by) - pad).floor().max(0.0) as usize).min(img.height);
    let x1 = ((ax.max(bx) + pad).ceil().max(0.0) as usize).min(img.width);
    let y1 = ((ay.max(by) + pad).ceil().max(0.0) as usize).min(img.height);
    let vx = bx - ax;
    let vy = by - ay;
    let len_sq = (vx * vx + vy * vy).max(1.0e-12);
    let half_w = 0.5 * width_px;

    for py in y0..y1 {
        for px in x0..x1 {
            let ux = px as f64 + 0.5 - ax;
            let uy = py as f64 + 0.5 - ay;
            let t = ((ux * vx + uy * vy) / len_sq).clamp(0.0, 1.0);
            let dist = (ux - t * vx).hypot(uy - t * vy) - half_w;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            blend_pixel(img, px, py, color, cov);
        }
    }
}

/// Draws an N-point star using winding-aware point-in-polygon with 2x2 subsampling.
pub fn fill_star_aa(
    img: &mut RgbaImage,
    cx: f64,
    cy: f64,
    r_outer: f64,
    r_inner: f64,
    points: usize,
    color: [u8; 4],
) {
    let n = points * 2;
    let mut poly = Vec::with_capacity(n);
    for i in 0..n {
        let ang = (i as f64) * std::f64::consts::PI / (points as f64) - std::f64::consts::FRAC_PI_2;
        let r = if i % 2 == 0 { r_outer } else { r_inner };
        poly.push((cx + r * ang.cos(), cy + r * ang.sin()));
    }
    let x0 = ((cx - r_outer - 1.0).floor().max(0.0) as usize).min(img.width);
    let y0 = ((cy - r_outer - 1.0).floor().max(0.0) as usize).min(img.height);
    let x1 = ((cx + r_outer + 1.0).ceil().max(0.0) as usize).min(img.width);
    let y1 = ((cy + r_outer + 1.0).ceil().max(0.0) as usize).min(img.height);

    for py in y0..y1 {
        for px in x0..x1 {
            let mut hits = 0_u8;
            for sy in [0.25, 0.75] {
                for sx in [0.25, 0.75] {
                    if point_in_poly(px as f64 + sx, py as f64 + sy, &poly) {
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                blend_pixel(img, px, py, color, hits as f64 / 4.0);
            }
        }
    }
}

fn point_in_poly(x: f64, y: f64, poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let mut j = poly.len().saturating_sub(1);
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}
