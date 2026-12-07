//! Shared Adam optimizer, symmetric int8 quantization, 3-layer MLP trainer, and Rust
//! constant array formatter for offline Tiny-MLP training in `kurva-eval`.

use std::fmt::Write as _;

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

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32, weight_decay: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1.0e-8f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i] + weight_decay * params[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            params[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

pub struct QLayer {
    pub w: Vec<i8>,
    pub sw: f32,
    pub b: Vec<i8>,
    pub sb: f32,
}

fn quantize_vec(v: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let scale = (max_abs / 127.0).max(1.0e-8);
    let q = v
        .iter()
        .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

pub fn quantize_layer(w: &[f32], b: &[f32]) -> QLayer {
    let (qw, sw) = quantize_vec(w);
    let (qb, sb) = quantize_vec(b);
    QLayer {
        w: qw,
        sw,
        b: qb,
        sb,
    }
}

pub fn train_3layer<const IN: usize, const OUT: usize>(
    rng: &mut Rng,
    train: &[([f32; IN], usize)],
    epochs: usize,
) -> (QLayer, QLayer, QLayer) {
    let mut init = |fan_in: usize, n: usize| -> Vec<f32> {
        let s = (2.0 / fan_in as f64).sqrt();
        (0..n).map(|_| rng.range(-s, s) as f32).collect()
    };
    let (mut w1, mut b1) = (init(IN, 24 * IN), vec![0.0; 24]);
    let (mut w2, mut b2) = (init(24, 16 * 24), vec![0.0; 16]);
    let (mut w3, mut b3) = (init(16, OUT * 16), vec![0.0; OUT]);
    let (mut aw1, mut ab1) = (Adam::new(24 * IN), Adam::new(24));
    let (mut aw2, mut ab2) = (Adam::new(16 * 24), Adam::new(16));
    let (mut aw3, mut ab3) = (Adam::new(OUT * 16), Adam::new(OUT));
    let mut order: Vec<usize> = (0..train.len()).collect();

    for epoch in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr =
            (0.5 * 0.004 * (1.0 + (std::f32::consts::PI * epoch as f32 / epochs as f32).cos()))
                .max(1.0e-5);
        for chunk in order.chunks(128) {
            let (mut gw1, mut gb1) = (vec![0.0f32; 24 * IN], vec![0.0f32; 24]);
            let (mut gw2, mut gb2) = (vec![0.0f32; 16 * 24], vec![0.0f32; 16]);
            let (mut gw3, mut gb3) = (vec![0.0f32; OUT * 16], vec![0.0f32; OUT]);
            let inv_b = 1.0 / chunk.len() as f32;
            for &idx in chunk {
                let (x, y) = &train[idx];
                let h1: [f32; 24] = std::array::from_fn(|i| {
                    (0..IN)
                        .fold(b1[i], |s, j| s + w1[i * IN + j] * x[j])
                        .max(0.0)
                });
                let h2: [f32; 16] = std::array::from_fn(|i| {
                    (0..24)
                        .fold(b2[i], |s, j| s + w2[i * 24 + j] * h1[j])
                        .max(0.0)
                });
                let logits: [f32; OUT] =
                    std::array::from_fn(|i| (0..16).fold(b3[i], |s, j| s + w3[i * 16 + j] * h2[j]));
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps = logits.map(|l| (l - max_l).exp());
                let sum: f32 = exps.iter().sum();
                let dl: [f32; OUT] = std::array::from_fn(|i| {
                    let t = if i == *y {
                        0.95 + 0.05 / OUT as f32
                    } else {
                        0.05 / OUT as f32
                    };
                    (exps[i] / sum - t) * inv_b
                });
                let mut dh2 = [0.0f32; 16];
                for i in 0..OUT {
                    gb3[i] += dl[i];
                    for j in 0..16 {
                        gw3[i * 16 + j] += dl[i] * h2[j];
                        dh2[j] += dl[i] * w3[i * 16 + j];
                    }
                }
                for j in 0..16 {
                    if h2[j] <= 0.0 {
                        dh2[j] = 0.0;
                    }
                }
                let mut dh1 = [0.0f32; 24];
                for i in 0..16 {
                    gb2[i] += dh2[i];
                    for j in 0..24 {
                        gw2[i * 24 + j] += dh2[i] * h1[j];
                        dh1[j] += dh2[i] * w2[i * 24 + j];
                    }
                }
                for j in 0..24 {
                    if h1[j] <= 0.0 {
                        dh1[j] = 0.0;
                    }
                }
                for i in 0..24 {
                    gb1[i] += dh1[i];
                    for j in 0..IN {
                        gw1[i * IN + j] += dh1[i] * x[j];
                    }
                }
            }
            aw1.step(&mut w1, &gw1, lr, 1.0e-4);
            ab1.step(&mut b1, &gb1, lr, 1.0e-4);
            aw2.step(&mut w2, &gw2, lr, 1.0e-4);
            ab2.step(&mut b2, &gb2, lr, 1.0e-4);
            aw3.step(&mut w3, &gw3, lr, 1.0e-4);
            ab3.step(&mut b3, &gb3, lr, 1.0e-4);
        }
    }
    (
        quantize_layer(&w1, &b1),
        quantize_layer(&w2, &b2),
        quantize_layer(&w3, &b3),
    )
}

pub fn eval_quantized<const IN: usize, const OUT: usize>(
    data: &[([f32; IN], usize)],
    l1: &QLayer,
    l2: &QLayer,
    l3: &QLayer,
) -> f64 {
    let mut correct = 0usize;
    for (x, label) in data {
        let h1: [f32; 24] = std::array::from_fn(|i| {
            (0..IN)
                .fold((l1.b[i] as f32) * l1.sb, |a, j| {
                    a + (l1.w[i * IN + j] as f32) * l1.sw * x[j]
                })
                .max(0.0)
        });
        let h2: [f32; 16] = std::array::from_fn(|i| {
            (0..24)
                .fold((l2.b[i] as f32) * l2.sb, |a, j| {
                    a + (l2.w[i * 24 + j] as f32) * l2.sw * h1[j]
                })
                .max(0.0)
        });
        let logits: [f32; OUT] = std::array::from_fn(|i| {
            (0..16).fold((l3.b[i] as f32) * l3.sb, |a, j| {
                a + (l3.w[i * 16 + j] as f32) * l3.sw * h2[j]
            })
        });
        let pred = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if pred == *label {
            correct += 1;
        }
    }
    correct as f64 / data.len().max(1) as f64
}

pub fn fmt_i8_array(out: &mut String, name: &str, vals: &[i8]) {
    let _ = writeln!(out, "pub(crate) const {name}: [i8; {}] = [", vals.len());
    for chunk in vals.chunks(24) {
        out.push_str("    ");
        for (idx, v) in chunk.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{v},");
        }
        out.push('\n');
    }
    out.push_str("];\n");
}
