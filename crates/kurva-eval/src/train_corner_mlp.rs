//! Offline synthetic 17-vertex dataset generator and KMLP v1 (`48 -> 320 -> 320 -> 320 (res) -> 96 -> 4`)
//! bootstrap binary exporter (`crates/kurva-poly/assets/corner_mlp.bin`).

use std::f64::consts::PI;

use kurva_color::kmlp_gemm::forward_batch;
use kurva_color::kmlp_loader::{KmlpActivation, KmlpModel, KmlpModelKind};
use kurva_poly::corner_features::{extract_corner_48, CORNER_SCHEMA_HASH};
use kurva_types::Point2D;

use crate::mlp_optim::{quantize_kmlp_layer, train_head, Rng};

const SEED: u64 = 0x4B55_5256_4136_4101;
const SAMPLES_PER_CLASS: usize = 3_000;
const EPOCHS: usize = 50;

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

pub fn gen_corner_window(rng: &mut Rng, cls: usize) -> [Point2D<f64>; 17] {
    let base_rot = rng.range(0.0, 2.0 * PI);
    let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
    let jit = |r: &mut Rng, s: f64| Point2D::new(r.range(-s, s), r.range(-s, s));
    match cls {
        0 => {
            let (r, asp, step) = (
                rng.range(14.0, 120.0),
                rng.range(0.65, 1.5),
                sign * rng.range(0.08, 0.22),
            );
            std::array::from_fn(|k| {
                let a = (k as f64 - 8.0) * step;
                let j = jit(rng, 0.04);
                rot(
                    Point2D::new(r * a.cos() + j.x, r * asp * a.sin() + j.y),
                    base_rot,
                )
            })
        }
        1 => {
            let turn = sign * rng.range(20.0_f64.to_radians(), 160.0_f64.to_radians());
            let step_in = rng.range(4.0, 22.0);
            let step_out = rng.range(4.0, 22.0);
            let (s, c) = turn.sin_cos();
            std::array::from_fn(|k| {
                let j = if k == 8 {
                    Point2D::new(0.0, 0.0)
                } else {
                    jit(rng, 0.05)
                };
                let p = if k <= 8 {
                    let d = (8 - k) as f64 * step_in;
                    Point2D::new(-d + j.x, j.y)
                } else {
                    let d = (k - 8) as f64 * step_out;
                    Point2D::new(d * c + j.x, d * s + j.y)
                };
                rot(p, base_rot)
            })
        }
        2 => {
            let (r, step) = (rng.range(16.0, 90.0), sign * rng.range(0.09, 0.22));
            let cusp = sign * rng.range(12.0_f64.to_radians(), 75.0_f64.to_radians());
            let leg = rng.range(4.0, 20.0);
            let (s, c) = (PI * 0.5 * sign + cusp).sin_cos();
            let pc = Point2D::new(r, 0.0);
            let mut raw = std::array::from_fn(|k| {
                let j = if k == 8 {
                    Point2D::new(0.0, 0.0)
                } else {
                    jit(rng, 0.04)
                };
                if k <= 8 {
                    let a = (k as f64 - 8.0) * step;
                    Point2D::new(r * a.cos() + j.x, r * a.sin() + j.y)
                } else {
                    let d = (k - 8) as f64 * leg;
                    Point2D::new(pc.x + d * c + j.x, pc.y + d * s + j.y)
                }
            });
            if rng.next_u64() & 1 == 1 {
                raw.reverse();
            }
            raw.map(|p| rot(p, base_rot))
        }
        _ => {
            let scale = rng.range(4.0, 18.0);
            let amp = sign * rng.range(0.35, 1.1);
            let use_jit = (rng.next_u64() & 1) == 0;
            std::array::from_fn(|k| {
                let t = (k as f64 - 8.0) * 0.22;
                let j = if use_jit {
                    jit(rng, 0.03)
                } else {
                    Point2D::new(0.0, 0.0)
                };
                rot(
                    Point2D::new(t * scale * 2.5 + j.x, amp * scale * t * t * t + j.y),
                    base_rot,
                )
            })
        }
    }
}

fn build_residual_5layer_corner(
    (w1, b1, w2, b2): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
) -> KmlpModel {
    let (in_d, d1, d2, d3, d4, out_d) = (48, 320, 320, 320, 96, 4);
    let inv_11 = 1.0f32 / 1.1f32;
    let inv_101 = 1.0f32 / 1.01f32;

    let mut l0_w = vec![0.0f32; d1 * in_d];
    for j in 0..in_d {
        l0_w[(2 * j) * in_d + j] = 1.0;
        l0_w[(2 * j + 1) * in_d + j] = -1.0;
    }
    let mut l1_w = vec![0.0f32; d2 * d1];
    for j in 0..in_d {
        l1_w[(2 * j) * d1 + (2 * j)] = inv_11;
        l1_w[(2 * j) * d1 + (2 * j + 1)] = -inv_11;
        l1_w[(2 * j + 1) * d1 + (2 * j)] = -inv_11;
        l1_w[(2 * j + 1) * d1 + (2 * j + 1)] = inv_11;
    }
    let l2_w = vec![0.0f32; d3 * d2];
    let mut l2 = quantize_kmlp_layer(d2, d3, KmlpActivation::LeakyRelu01, &l2_w, vec![0.0; d3]);
    l2.has_residual = true;

    let mut l3_w = vec![0.0f32; d4 * d3];
    for i in 0..d4 {
        for j in 0..in_d {
            let v = w1[i * in_d + j] * inv_101;
            l3_w[i * d3 + (2 * j)] = v;
            l3_w[i * d3 + (2 * j + 1)] = -v;
        }
    }
    KmlpModel {
        kind: KmlpModelKind::Corner,
        feature_schema_hash: CORNER_SCHEMA_HASH,
        temperature: 1.0,
        layers: vec![
            quantize_kmlp_layer(in_d, d1, KmlpActivation::LeakyRelu01, &l0_w, vec![0.0; d1]),
            quantize_kmlp_layer(d1, d2, KmlpActivation::LeakyRelu01, &l1_w, vec![0.0; d2]),
            l2,
            quantize_kmlp_layer(d3, d4, KmlpActivation::LeakyRelu01, &l3_w, b1),
            quantize_kmlp_layer(d4, out_d, KmlpActivation::Identity, &w2, b2),
        ],
    }
}

pub fn train_and_export() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng(SEED);
    let mut dataset = Vec::with_capacity(SAMPLES_PER_CLASS * 4);
    for cls in 0..4 {
        for _ in 0..SAMPLES_PER_CLASS {
            let win = gen_corner_window(&mut rng, cls);
            dataset.push((extract_corner_48(&win, None), cls, [0.0f32; 4]));
        }
    }
    for i in (1..dataset.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        dataset.swap(i, j);
    }
    let (train, val) = dataset.split_at((dataset.len() * 8) / 10);
    let head = train_head::<48, 4, 4>(&mut rng, train, 96, EPOCHS);
    let model = build_residual_5layer_corner(head);

    let flat_in: Vec<f32> = val.iter().flat_map(|(f, _, _)| f.iter().copied()).collect();
    let logits = forward_batch(&model, &flat_in, val.len());
    let mut correct = 0usize;
    for (i, (_, cls, _)) in val.iter().enumerate() {
        let row = &logits[i * 4..(i + 1) * 4];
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
        "corner_mlp KMLP v1 val_acc = {:.2}% ({} samples)",
        acc * 100.0,
        val.len()
    );
    if acc < 0.93 {
        return Err(format!("corner validation accuracy {:.2}% < 93.0%", acc * 100.0).into());
    }
    std::fs::create_dir_all("crates/kurva-poly/assets")?;
    let bytes = model.to_bytes();
    std::fs::write("crates/kurva-poly/assets/corner_mlp.bin", &bytes)?;
    println!(
        "wrote crates/kurva-poly/assets/corner_mlp.bin ({} bytes, schema=0x{:016x})",
        bytes.len(),
        CORNER_SCHEMA_HASH
    );
    Ok(())
}
