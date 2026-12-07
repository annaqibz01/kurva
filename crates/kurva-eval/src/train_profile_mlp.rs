//! Offline synthetic raster dataset generator and KMLP v1 (`64 -> 512 -> 1024 -> 768 -> 512 -> 6`)
//! bootstrap binary exporter (`crates/kurva-color/assets/profile_mlp.bin`).

use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, ImageDecoder};
use kurva_color::kmlp_gemm::forward_batch;
use kurva_color::kmlp_loader::KmlpModelKind;
use kurva_color::profile_features::{extract_profile_64, PROFILE_SCHEMA_HASH};

use crate::mlp_optim::{build_5layer_kmlp, train_head, Rng};

const SEED: u64 = 0x4B55_5256_4136_4202;
const SAMPLES_PER_CLASS: usize = 300;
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
    rgb
}

fn draw_gradient(rng: &mut Rng, w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let (c0, c1) = (rand_color(rng), rand_color(rng));
    let radial = (rng.next_u64() & 1) == 0;
    for y in 0..h {
        for x in 0..w {
            let t = if radial {
                ((x as f64 - w as f64 * 0.5).hypot(y as f64 - h as f64 * 0.5)
                    / (w.max(h) as f64 * 0.7))
                    .clamp(0.0, 1.0)
            } else {
                (x as f64 / w as f64 * 0.6 + y as f64 / h as f64 * 0.4).clamp(0.0, 1.0)
            };
            let i = (y * w + x) * 3;
            for c in 0..3 {
                rgb[i + c] = (c0[c] as f64 * (1.0 - t) + c1[c] as f64 * t).round() as u8;
            }
        }
    }
    rgb
}

fn draw_photo(rng: &mut Rng, w: usize, h: usize) -> Vec<u8> {
    let mut rgb = draw_gradient(rng, w, h);
    for px in rgb.as_chunks_mut::<3>().0 {
        for ch in px.iter_mut() {
            let n = rng.range(-28.0, 28.0);
            *ch = (f64::from(*ch) + n).round().clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

fn gen_sample(rng: &mut Rng, cls: usize) -> ([f32; 64], usize, [f32; 6]) {
    let w = 64 + (rng.next_u64() as usize % 33);
    let h = 64 + (rng.next_u64() as usize % 33);
    let (rgb, qf, lam) = match cls {
        0 => {
            if (rng.next_u64() & 1) == 0 {
                let q = 35 + (rng.next_u64() as u8 % 45);
                let clean = draw_shapes(rng, w, h, true);
                (jpeg_roundtrip(&clean, w, h, q), f32::from(q) / 100.0, 0.35)
            } else {
                (draw_shapes(rng, w, h, true), 1.0, 0.15)
            }
        }
        1 => (draw_thin_typography(rng, w, h), 0.95, 0.08),
        2 => (draw_gradient(rng, w, h), 0.98, 0.45),
        _ => (draw_photo(rng, w, h), 0.85, 0.60),
    };
    let feat = extract_profile_64(&rgb, None, w, h);
    (feat, cls, [0.0, 0.0, 0.0, 0.0, qf, lam])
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
    let head = train_head::<64, 4, 6>(&mut rng, train, 64, EPOCHS);
    let model = build_5layer_kmlp(
        KmlpModelKind::Profile,
        PROFILE_SCHEMA_HASH,
        [64, 512, 1024, 768, 512, 6],
        64,
        head,
    );

    let flat_in: Vec<f32> = val.iter().flat_map(|(f, _, _)| f.iter().copied()).collect();
    let logits = forward_batch(&model, &flat_in, val.len());
    let mut correct = 0usize;
    for (i, (_, cls, _)) in val.iter().enumerate() {
        let row = &logits[i * 6..i * 6 + 4];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, _)| k)
            .unwrap_or(0);
        if pred == *cls {
            correct += 1;
        }
    }
    let acc = correct as f64 / val.len().max(1) as f64;
    println!(
        "profile_mlp KMLP v1 val_acc = {:.2}% ({} samples)",
        acc * 100.0,
        val.len()
    );
    if acc < 0.90 {
        return Err(format!("profile validation accuracy {:.2}% < 90.0%", acc * 100.0).into());
    }
    std::fs::create_dir_all("crates/kurva-color/assets")?;
    let bytes = model.to_bytes();
    std::fs::write("crates/kurva-color/assets/profile_mlp.bin", &bytes)?;
    println!(
        "wrote crates/kurva-color/assets/profile_mlp.bin ({} bytes, schema=0x{:016x})",
        bytes.len(),
        PROFILE_SCHEMA_HASH
    );
    Ok(())
}
