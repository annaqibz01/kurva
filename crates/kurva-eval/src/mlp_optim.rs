//! Shared Adam optimizer, symmetric per-channel int8 quantizer, and 5-layer KMLP v1 builder.

use kurva_color::kmlp_loader::{KmlpActivation, KmlpLayer, KmlpModel, KmlpModelKind};

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
}

impl Adam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32, wd: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1.0e-8f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i] + wd * params[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            params[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

/// Quantize a row-major `[out_dim, in_dim]` weight matrix per output channel into `KmlpLayer`.
pub fn quantize_kmlp_layer(
    in_dim: usize,
    out_dim: usize,
    activation: KmlpActivation,
    w_f32: &[f32],
    biases: Vec<f32>,
) -> KmlpLayer {
    let mut weight_scales = Vec::with_capacity(out_dim);
    let mut weights_i8 = Vec::with_capacity(out_dim * in_dim);
    for row in w_f32.chunks_exact(in_dim) {
        let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = (max_abs / 127.0).max(1.0e-8);
        weight_scales.push(scale);
        for &x in row {
            weights_i8.push((x / scale).round().clamp(-127.0, 127.0) as i8);
        }
    }
    KmlpLayer {
        in_dim,
        out_dim,
        activation,
        has_residual: false,
        weight_scales,
        biases,
        weights_i8,
    }
}

pub fn train_head<const IN: usize, const CLS: usize, const OUT: usize>(
    rng: &mut Rng,
    train: &[([f32; IN], usize, [f32; OUT])],
    hidden: usize,
    epochs: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let s1 = (2.0 / IN as f64).sqrt();
    let s2 = (2.0 / hidden as f64).sqrt();
    let mut w1: Vec<f32> = (0..hidden * IN)
        .map(|_| rng.range(-s1, s1) as f32)
        .collect();
    let mut b1 = vec![0.0f32; hidden];
    let mut w2: Vec<f32> = (0..OUT * hidden)
        .map(|_| rng.range(-s2, s2) as f32)
        .collect();
    let mut b2 = vec![0.0f32; OUT];
    let (mut aw1, mut ab1) = (Adam::new(w1.len()), Adam::new(b1.len()));
    let (mut aw2, mut ab2) = (Adam::new(w2.len()), Adam::new(b2.len()));
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut h = vec![0.0f32; hidden];
    let mut logits = [0.0f32; OUT];

    for epoch in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr =
            (0.5 * 0.004 * (1.0 + (std::f32::consts::PI * epoch as f32 / epochs as f32).cos()))
                .max(1.0e-5);
        for chunk in order.chunks(128) {
            let (mut gw1, mut gb1) = (vec![0.0f32; w1.len()], vec![0.0f32; hidden]);
            let (mut gw2, mut gb2) = (vec![0.0f32; w2.len()], vec![0.0f32; OUT]);
            let inv_b = 1.0 / chunk.len() as f32;
            for &idx in chunk {
                let (x, cls, targets) = &train[idx];
                for i in 0..hidden {
                    let z: f32 = (0..IN).fold(b1[i], |s, j| s + w1[i * IN + j] * x[j]);
                    h[i] = if z >= 0.0 { z } else { 0.1 * z };
                }
                for i in 0..OUT {
                    logits[i] = (0..hidden).fold(b2[i], |s, j| s + w2[i * hidden + j] * h[j]);
                }
                let max_l = logits[..CLS]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut exps = [0.0f32; OUT];
                let mut sum = 0.0f32;
                for i in 0..CLS {
                    exps[i] = (logits[i] - max_l).exp();
                    sum += exps[i];
                }
                let mut dl = [0.0f32; OUT];
                for i in 0..CLS {
                    let t = if i == *cls {
                        0.96 + 0.04 / CLS as f32
                    } else {
                        0.04 / CLS as f32
                    };
                    dl[i] = (exps[i] / sum - t) * inv_b;
                }
                for i in CLS..OUT {
                    dl[i] = 2.0 * (logits[i] - targets[i]) * inv_b;
                }
                let mut dh = vec![0.0f32; hidden];
                for i in 0..OUT {
                    gb2[i] += dl[i];
                    for j in 0..hidden {
                        gw2[i * hidden + j] += dl[i] * h[j];
                        dh[j] += dl[i] * w2[i * hidden + j];
                    }
                }
                for i in 0..hidden {
                    let dz = if h[i] >= 0.0 { dh[i] } else { 0.1 * dh[i] };
                    gb1[i] += dz;
                    for j in 0..IN {
                        gw1[i * IN + j] += dz * x[j];
                    }
                }
            }
            aw1.step(&mut w1, &gw1, lr, 1.0e-4);
            ab1.step(&mut b1, &gb1, lr, 1.0e-4);
            aw2.step(&mut w2, &gw2, lr, 1.0e-4);
            ab2.step(&mut b2, &gb2, lr, 1.0e-4);
        }
    }
    (w1, b1, w2, b2)
}

/// Embed a trained 2-layer `(IN -> H_head -> OUT)` network into a full 5-layer KMLP v1 model
/// `(IN -> d1 -> d2 -> d3 -> d4 -> OUT)` using exact `LeakyReLU(x) - LeakyReLU(-x) = 1.1 * x` skip encoding.
pub fn build_5layer_kmlp(
    kind: KmlpModelKind,
    schema_hash: u64,
    dims: [usize; 6],
    head_hidden: usize,
    (w1, b1, w2, b2): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
) -> KmlpModel {
    let [in_d, d1, d2, d3, d4, out_d] = dims;
    let inv_11 = 1.0f32 / 1.1f32;
    let mut l1_w = vec![0.0f32; d1 * in_d];
    for j in 0..in_d {
        l1_w[(2 * j) * in_d + j] = 1.0;
        l1_w[(2 * j + 1) * in_d + j] = -1.0;
    }
    let mut l2_w = vec![0.0f32; d2 * d1];
    for j in 0..in_d {
        l2_w[(2 * j) * d1 + (2 * j)] = inv_11;
        l2_w[(2 * j) * d1 + (2 * j + 1)] = -inv_11;
        l2_w[(2 * j + 1) * d1 + (2 * j)] = -inv_11;
        l2_w[(2 * j + 1) * d1 + (2 * j + 1)] = inv_11;
    }
    let mut l3_w = vec![0.0f32; d3 * d2];
    for j in 0..in_d {
        l3_w[(2 * j) * d2 + (2 * j)] = inv_11;
        l3_w[(2 * j) * d2 + (2 * j + 1)] = -inv_11;
        l3_w[(2 * j + 1) * d2 + (2 * j)] = -inv_11;
        l3_w[(2 * j + 1) * d2 + (2 * j + 1)] = inv_11;
    }
    let mut l4_w = vec![0.0f32; d4 * d3];
    let mut l4_b = vec![0.0f32; d4];
    for i in 0..head_hidden.min(d4) {
        l4_b[i] = b1[i];
        for j in 0..in_d {
            let v = w1[i * in_d + j] * inv_11;
            l4_w[i * d3 + (2 * j)] = v;
            l4_w[i * d3 + (2 * j + 1)] = -v;
        }
    }
    let mut l5_w = vec![0.0f32; out_d * d4];
    for i in 0..out_d {
        for j in 0..head_hidden.min(d4) {
            l5_w[i * d4 + j] = w2[i * head_hidden + j];
        }
    }
    KmlpModel {
        kind,
        feature_schema_hash: schema_hash,
        temperature: 1.0,
        layers: vec![
            quantize_kmlp_layer(in_d, d1, KmlpActivation::LeakyRelu01, &l1_w, vec![0.0; d1]),
            quantize_kmlp_layer(d1, d2, KmlpActivation::LeakyRelu01, &l2_w, vec![0.0; d2]),
            quantize_kmlp_layer(d2, d3, KmlpActivation::LeakyRelu01, &l3_w, vec![0.0; d3]),
            quantize_kmlp_layer(d3, d4, KmlpActivation::LeakyRelu01, &l4_w, l4_b),
            quantize_kmlp_layer(d4, out_d, KmlpActivation::Identity, &l5_w, b2),
        ],
    }
}
