//! Hardware-adaptive safe-Rust tiled batched GEMM engine using `pulp` runtime SIMD dispatch.

use pulp::{Arch, Scalar, Simd, WithSimd};

use crate::kmlp_loader::{KmlpActivation, KmlpLayer, KmlpModel};

const TILE_O: usize = 16;
const TILE_K: usize = 64;

struct TiledLayerOp<'a> {
    layer: &'a KmlpLayer,
    input: &'a [f32],
    output: &'a mut [f32],
    batch: usize,
}

impl WithSimd for TiledLayerOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let in_dim = self.layer.in_dim;
        let out_dim = self.layer.out_dim;
        let batch = self.batch;

        for (n, out_row) in self.output.chunks_exact_mut(out_dim).enumerate() {
            let _ = n;
            out_row.fill(0.0);
        }

        let mut w_tile = [0.0f32; TILE_O * TILE_K];
        let mut o0 = 0usize;
        while o0 < out_dim {
            let o1 = (o0 + TILE_O).min(out_dim);
            let o_span = o1 - o0;
            let mut k0 = 0usize;
            while k0 < in_dim {
                let k1 = (k0 + TILE_K).min(in_dim);
                let k_span = k1 - k0;

                for oi in 0..o_span {
                    let w_row =
                        &self.layer.weights_i8[(o0 + oi) * in_dim + k0..(o0 + oi) * in_dim + k1];
                    let dst = &mut w_tile[oi * k_span..(oi + 1) * k_span];
                    for (d, &w) in dst.iter_mut().zip(w_row.iter()) {
                        *d = f32::from(w);
                    }
                }

                for n in 0..batch {
                    let x_sub = &self.input[n * in_dim + k0..n * in_dim + k1];
                    let (x_vec, x_tail) = S::as_simd_f32s(x_sub);
                    let out_row = &mut self.output[n * out_dim..n * out_dim + out_dim];

                    for oi in 0..o_span {
                        let w_sub = &w_tile[oi * k_span..(oi + 1) * k_span];
                        let (w_vec, w_tail) = S::as_simd_f32s(w_sub);
                        let mut acc = simd.splat_f32s(0.0);
                        for (&wv, &xv) in w_vec.iter().zip(x_vec.iter()) {
                            acc = simd.mul_add_f32s(wv, xv, acc);
                        }
                        let mut dot = simd.reduce_sum_f32s(acc);
                        for (&wt, &xt) in w_tail.iter().zip(x_tail.iter()) {
                            dot += wt * xt;
                        }
                        out_row[o0 + oi] += dot;
                    }
                }

                k0 = k1;
            }
            o0 = o1;
        }

        let is_leaky = self.layer.activation == KmlpActivation::LeakyRelu01;
        let apply_res = self.layer.has_residual && in_dim == out_dim;
        for n in 0..batch {
            let in_row = &self.input[n * in_dim..(n + 1) * in_dim];
            let out_row = &mut self.output[n * out_dim..(n + 1) * out_dim];
            for o in 0..out_dim {
                let mut v = out_row[o] * self.layer.weight_scales[o] + self.layer.biases[o];
                if is_leaky && v < 0.0 {
                    v *= 0.1;
                }
                if apply_res {
                    v += in_row[o];
                }
                out_row[o] = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
}

/// Run a batched forward pass across all layers using runtime SIMD dispatch (`pulp::Arch`).
pub fn forward_batch(model: &KmlpModel, inputs: &[f32], batch_size: usize) -> Vec<f32> {
    let arch = Arch::new();
    forward_batch_with(model, inputs, batch_size, |op| arch.dispatch(op))
}

/// Run a batched forward pass forced through the scalar backend (for equivalence tests).
pub fn forward_batch_scalar(model: &KmlpModel, inputs: &[f32], batch_size: usize) -> Vec<f32> {
    let scalar = Scalar::new();
    forward_batch_with(model, inputs, batch_size, |op| op.with_simd(scalar))
}

fn forward_batch_with<F>(
    model: &KmlpModel,
    inputs: &[f32],
    batch_size: usize,
    mut exec: F,
) -> Vec<f32>
where
    F: FnMut(TiledLayerOp<'_>),
{
    if batch_size == 0 || model.layers.is_empty() {
        return Vec::new();
    }
    let first_in = model.layers[0].in_dim;
    if inputs.len() != batch_size.saturating_mul(first_in) {
        return Vec::new();
    }
    let max_dim = model
        .layers
        .iter()
        .map(|l| l.in_dim.max(l.out_dim))
        .max()
        .unwrap_or(first_in);
    let mut buf_a = vec![0.0f32; batch_size * max_dim];
    let mut buf_b = vec![0.0f32; batch_size * max_dim];
    buf_a[..inputs.len()].copy_from_slice(inputs);

    let mut cur_dim = first_in;
    for layer in &model.layers {
        let in_len = batch_size * cur_dim;
        let out_len = batch_size * layer.out_dim;
        exec(TiledLayerOp {
            layer,
            input: &buf_a[..in_len],
            output: &mut buf_b[..out_len],
            batch: batch_size,
        });
        buf_a[..out_len].copy_from_slice(&buf_b[..out_len]);
        cur_dim = layer.out_dim;
    }
    buf_a[..batch_size * cur_dim].to_vec()
}

/// Compute temperature-scaled softmax probabilities `softmax(logits / T*)`.
pub fn temperature_softmax(logits: &[f32], temperature: f32, out: &mut [f32]) -> bool {
    if logits.is_empty()
        || logits.len() != out.len()
        || !temperature.is_finite()
        || temperature <= 0.0
    {
        return false;
    }
    let inv_t = 1.0 / temperature;
    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let s = l * inv_t;
        if s.is_finite() && s > max_v {
            max_v = s;
        }
    }
    if !max_v.is_finite() {
        return false;
    }
    let mut sum = 0.0f32;
    for (dst, &l) in out.iter_mut().zip(logits.iter()) {
        let v = ((l * inv_t) - max_v).exp();
        *dst = if v.is_finite() { v } else { 0.0 };
        sum += *dst;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return false;
    }
    let inv_sum = 1.0 / sum;
    for dst in out.iter_mut() {
        *dst *= inv_sum;
    }
    true
}
