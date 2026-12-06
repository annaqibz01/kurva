//! Deterministic 8x8 block DCT quantization and 4:2:0 chroma subsampling bleed.

use crate::RgbaImage;

/// Applies deterministic 8x8 block DCT quantization + 4:2:0 chroma subsampling bleed.
pub fn apply_jpeg_artifacts(img: &mut RgbaImage, quality: u8) {
    let w = img.width;
    let h = img.height;
    let q_scale = match quality {
        0..=45 => 24.0,
        46..=70 => 12.0,
        _ => 6.0,
    };
    let mut y_plane = vec![0.0_f64; w * h];
    let mut cb_plane = vec![0.0_f64; w * h];
    let mut cr_plane = vec![0.0_f64; w * h];

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let r = p[0] as f64;
            let g = p[1] as f64;
            let b = p[2] as f64;
            let idx = y * w + x;
            y_plane[idx] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
            cb_plane[idx] = -0.1687 * r - 0.3313 * g + 0.5 * b;
            cr_plane[idx] = 0.5 * r - 0.4187 * g - 0.0813 * b;
        }
    }

    subsample_420(&mut cb_plane, &mut cr_plane, w, h);
    quantize_8x8_blocks(&mut y_plane, w, h, q_scale);
    quantize_8x8_blocks(&mut cb_plane, w, h, q_scale * 1.5);
    quantize_8x8_blocks(&mut cr_plane, w, h, q_scale * 1.5);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let yy = y_plane[idx] + 128.0;
            let cb = cb_plane[idx];
            let cr = cr_plane[idx];
            let r = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
            let g = (yy - 0.34414 * cb - 0.71414 * cr).round().clamp(0.0, 255.0) as u8;
            let b = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
            let a = img.get_pixel(x, y)[3];
            img.set_pixel(x, y, [r, g, b, a]);
        }
    }
}

fn subsample_420(cb_plane: &mut [f64], cr_plane: &mut [f64], w: usize, h: usize) {
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let mut cb_sum = 0.0;
            let mut cr_sum = 0.0;
            let mut cnt = 0.0;
            for dy in 0..2 {
                for dx in 0..2 {
                    if x + dx < w && y + dy < h {
                        let idx = (y + dy) * w + (x + dx);
                        cb_sum += cb_plane[idx];
                        cr_sum += cr_plane[idx];
                        cnt += 1.0;
                    }
                }
            }
            let cb_avg = cb_sum / cnt;
            let cr_avg = cr_sum / cnt;
            for dy in 0..2 {
                for dx in 0..2 {
                    if x + dx < w && y + dy < h {
                        let idx = (y + dy) * w + (x + dx);
                        cb_plane[idx] = cb_avg;
                        cr_plane[idx] = cr_avg;
                    }
                }
            }
        }
    }
}

fn quantize_8x8_blocks(plane: &mut [f64], w: usize, h: usize, q_scale: f64) {
    let pi_16 = std::f64::consts::PI / 16.0;
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            let mut coeff = [0.0_f64; 64];
            for v in 0..8 {
                let cv = if v == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                for u in 0..8 {
                    let cu = if u == 0 {
                        std::f64::consts::FRAC_1_SQRT_2
                    } else {
                        1.0
                    };
                    let mut sum = 0.0;
                    for dy in 0..8 {
                        let py = (by + dy).min(h - 1);
                        let cy = ((2 * dy + 1) as f64 * (v as f64) * pi_16).cos();
                        for dx in 0..8 {
                            let px = (bx + dx).min(w - 1);
                            let cx = ((2 * dx + 1) as f64 * (u as f64) * pi_16).cos();
                            sum += plane[py * w + px] * cx * cy;
                        }
                    }
                    let q = q_scale * (1.0 + 0.35 * (u + v) as f64);
                    let val = 0.25 * cu * cv * sum;
                    coeff[v * 8 + u] = (val / q).round() * q;
                }
            }
            for dy in 0..8 {
                if by + dy >= h {
                    continue;
                }
                for dx in 0..8 {
                    if bx + dx >= w {
                        continue;
                    }
                    let mut sum = 0.0;
                    for v in 0..8 {
                        let cv = if v == 0 {
                            std::f64::consts::FRAC_1_SQRT_2
                        } else {
                            1.0
                        };
                        let cy = ((2 * dy + 1) as f64 * (v as f64) * pi_16).cos();
                        for u in 0..8 {
                            let cu = if u == 0 {
                                std::f64::consts::FRAC_1_SQRT_2
                            } else {
                                1.0
                            };
                            let cx = ((2 * dx + 1) as f64 * (u as f64) * pi_16).cos();
                            sum += 0.25 * cu * cv * coeff[v * 8 + u] * cx * cy;
                        }
                    }
                    plane[(by + dy) * w + (bx + dx)] = sum;
                }
            }
        }
    }
}
