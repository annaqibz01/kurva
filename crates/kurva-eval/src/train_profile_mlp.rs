//! Offline synthetic raster dataset generator and Adam trainer for the `kurva-color`
//! `12 -> 24 -> 16 -> 4` int8-quantized JPEG & edge profile classifier.

use std::fmt::Write as _;

use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, ImageDecoder};
use kurva_color::tiny_mlp_profile::extract_profile_features;

use crate::mlp_optim::{eval_quantized, fmt_i8_array, train_3layer, Rng};

const SEED: u64 = 0x4B55_5256_4136_4202;
const SAMPLES_PER_CLASS: usize = 6_000;
const EPOCHS: usize = 60;

fn rand_color(rng: &mut Rng) -> [u8; 3] {
    [
        (rng.next_u64() % 230 + 12) as u8,
        (rng.next_u64() % 230 + 12) as u8,
        (rng.next_u64() % 230 + 12) as u8,
    ]
}

fn draw_shapes(rng: &mut Rng, w: usize, h: usize, aa: bool) -> Vec<u8> {
    let bg = rand_color(rng);
    let mut rgb = vec![0u8; w * h * 3];
    for px in rgb.as_chunks_mut::<3>().0 {
        px.copy_from_slice(&bg);
    }
    let n_shapes = 2 + (rng.next_u64() as usize % 3);
    for _ in 0..n_shapes {
        let fg = rand_color(rng);
        let cx = rng.range(w as f64 * 0.2, w as f64 * 0.8);
        let cy = rng.range(h as f64 * 0.2, h as f64 * 0.8);
        let rad = rng.range(8.0, (w.min(h) as f64) * 0.32);
        let is_rect = (rng.next_u64() & 1) == 0;
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let dist = if is_rect {
                    dx.abs().max(dy.abs()) - rad
                } else {
                    dx.hypot(dy) - rad
                };
                let t = if aa {
                    (0.5 - dist).clamp(0.0, 1.0)
                } else if dist <= 0.0 {
                    1.0
                } else {
                    0.0
                };
                if t > 0.0 {
                    let i = (y * w + x) * 3;
                    for c in 0..3 {
                        rgb[i + c] =
                            (rgb[i + c] as f64 * (1.0 - t) + fg[c] as f64 * t).round() as u8;
                    }
                }
            }
        }
    }
    rgb
}

fn jpeg_roundtrip(rgb: &[u8], w: usize, h: usize, q: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(w * h);
    let mut enc = JpegEncoder::new_with_quality(&mut buf, q);
    let _ = enc.encode(rgb, w as u32, h as u32, ColorType::Rgb8.into());
    if let Ok(dec) = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(&buf)) {
        let mut out = vec![0u8; w * h * 3];
        if dec.read_image(&mut out).is_ok() {
            return out;
        }
    }
    rgb.to_vec()
}

fn draw_thin_typography(rng: &mut Rng, w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![245u8; w * h * 3];
    let fg = [(rng.next_u64() % 60) as u8; 3];
    let step = 6 + (rng.next_u64() as usize % 5);
    for y in (6..h.saturating_sub(6)).step_by(step) {
        let mut x = 6usize;
        while x + 6 < w.saturating_sub(6) {
            let gw = 4 + (rng.next_u64() as usize % 5);
            for yy in y..(y + gw).min(h - 2) {
                rgb[(yy * w + x) * 3..(yy * w + x) * 3 + 3].copy_from_slice(&fg);
            }
            for xx in x..(x + gw).min(w - 2) {
                rgb[(y * w + xx) * 3..(y * w + xx) * 3 + 3].copy_from_slice(&fg);
                let ym = (y + gw / 2).min(h - 2);
                rgb[(ym * w + xx) * 3..(ym * w + xx) * 3 + 3].copy_from_slice(&fg);
            }
            x += gw + 3;
        }
    }
    if (rng.next_u64() & 3) == 0 {
        jpeg_roundtrip(&rgb, w, h, 82)
    } else {
        rgb
    }
}

fn draw_other(rng: &mut Rng, w: usize, h: usize, sub: u64) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    match sub % 3 {
        0 => {
            // Smooth multi-stop gradient.
            let (c0, c1) = (rand_color(rng), rand_color(rng));
            for y in 0..h {
                for x in 0..w {
                    let t = (x as f64 / w as f64 * 0.6 + y as f64 / h as f64 * 0.4).clamp(0.0, 1.0);
                    let i = (y * w + x) * 3;
                    for c in 0..3 {
                        rgb[i + c] = (c0[c] as f64 * (1.0 - t) + c1[c] as f64 * t).round() as u8;
                    }
                }
            }
        }
        1 => {
            // Integer-upscaled pixel art (2x/4x grid).
            let k = if (rng.next_u64() & 1) == 0 { 2 } else { 4 };
            let pal = [
                rand_color(rng),
                rand_color(rng),
                rand_color(rng),
                rand_color(rng),
            ];
            for by in 0..(h / k + 1) {
                for bx in 0..(w / k + 1) {
                    let c = pal[(rng.next_u64() as usize) % pal.len()];
                    for dy in 0..k {
                        for dx in 0..k {
                            let (x, y) = (bx * k + dx, by * k + dy);
                            if x < w && y < h {
                                let i = (y * w + x) * 3;
                                rgb[i..i + 3].copy_from_slice(&c);
                            }
                        }
                    }
                }
            }
        }
        _ => {
            // Dense high-entropy texture.
            for px in rgb.as_chunks_mut::<3>().0 {
                px[0] = (rng.next_u64() & 0xFF) as u8;
                px[1] = (rng.next_u64() & 0xFF) as u8;
                px[2] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    rgb
}

fn gen_sample(rng: &mut Rng, cls: usize) -> ([f32; 12], usize) {
    let w = 64 + (rng.next_u64() as usize % 65);
    let h = 64 + (rng.next_u64() as usize % 65);
    let (rgb, alpha): (Vec<u8>, Option<Vec<u8>>) = match cls {
        0 => {
            let ox = (rng.next_u64() as usize) % 8;
            let oy = (rng.next_u64() as usize) % 8;
            let pw = w + ox;
            let ph = h + oy;
            let clean = draw_shapes(rng, pw, ph, true);
            let q = 35 + (rng.next_u64() as u8 % 41);
            let enc = jpeg_roundtrip(&clean, pw, ph, q);
            let mut cropped = vec![0u8; w * h * 3];
            for y in 0..h {
                let src = ((y + oy) * pw + ox) * 3;
                cropped[y * w * 3..(y + 1) * w * 3].copy_from_slice(&enc[src..src + w * 3]);
            }
            (cropped, None)
        }
        1 => {
            let rgb = draw_shapes(rng, w, h, true);
            let a = if (rng.next_u64() & 1) == 0 {
                Some(vec![255u8; w * h])
            } else {
                None
            };
            (rgb, a)
        }
        2 => (draw_thin_typography(rng, w, h), None),
        _ => {
            let sub = rng.next_u64();
            (draw_other(rng, w, h, sub), None)
        }
    };
    (extract_profile_features(&rgb, alpha.as_deref(), w, h), cls)
}

pub fn train_and_export() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng(SEED);
    let mut dataset = Vec::with_capacity(SAMPLES_PER_CLASS * 4);
    for cls in 0..4 {
        for _ in 0..SAMPLES_PER_CLASS {
            dataset.push(gen_sample(&mut rng, cls));
        }
    }
    for i in (1..dataset.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        dataset.swap(i, j);
    }
    let (train, val) = dataset.split_at((dataset.len() * 8) / 10);
    let (l1, l2, l3) = train_3layer::<12, 4>(&mut rng, train, EPOCHS);
    let val_acc = eval_quantized::<12, 4>(val, &l1, &l2, &l3);
    println!(
        "profile_mlp quantized val_acc = {:.2}% ({} samples)",
        val_acc * 100.0,
        val.len()
    );
    if val_acc < 0.95 {
        return Err(format!(
            "profile validation accuracy {:.2}% < 95.0%",
            val_acc * 100.0
        )
        .into());
    }
    let mut code = String::from(
        "//! Static int8-quantized weights for the JPEG & edge profile classifier (`12 -> 24 -> 16 -> 4`).\n\
         //! Generated offline by `kurva-eval --bin train_tiny_mlp -- --model profile`.\n\n",
    );
    let _ = writeln!(
        code,
        "pub(crate) const W1_SCALE: f32 = {:?};\npub(crate) const B1_SCALE: f32 = {:?};",
        l1.sw, l1.sb
    );
    let _ = writeln!(
        code,
        "pub(crate) const W2_SCALE: f32 = {:?};\npub(crate) const B2_SCALE: f32 = {:?};",
        l2.sw, l2.sb
    );
    let _ = writeln!(
        code,
        "pub(crate) const W3_SCALE: f32 = {:?};\npub(crate) const B3_SCALE: f32 = {:?};\n",
        l3.sw, l3.sb
    );
    fmt_i8_array(&mut code, "W1", &l1.w);
    fmt_i8_array(&mut code, "B1", &l1.b);
    fmt_i8_array(&mut code, "W2", &l2.w);
    fmt_i8_array(&mut code, "B2", &l2.b);
    fmt_i8_array(&mut code, "W3", &l3.w);
    fmt_i8_array(&mut code, "B3", &l3.b);
    std::fs::write("crates/kurva-color/src/tiny_mlp_profile_weights.rs", code)?;
    Ok(())
}
