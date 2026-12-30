//! Deterministic Weighted Median-Cut / variance-minimizing palette seeding in Oklab.

use std::collections::BTreeMap;

use kurva_types::{Oklab, MAX_OPAQUE_PALETTE};

use crate::colorspace::WorkingBuffer;

/// Weighted histogram cell storing accumulated Oklab color sums.
#[derive(Debug, Clone, Copy, Default)]
struct HistBin {
    weight: f64,
    sum_l: f64,
    sum_a: f64,
    sum_b: f64,
}

impl HistBin {
    fn mean(self) -> Oklab {
        if self.weight <= 0.0 {
            return Oklab::default();
        }
        Oklab::new(
            (self.sum_l / self.weight) as f32,
            (self.sum_a / self.weight) as f32,
            (self.sum_b / self.weight) as f32,
        )
    }
}

/// Color box used during iterative variance-guided splitting.
#[derive(Debug, Clone)]
struct ColorBox {
    bins: Vec<(u32, HistBin)>,
    total_weight: f64,
    variance: f64,
    axis: u8,
    split_val: f32,
    centroid: Oklab,
}

/// Compute per-pixel stability weights so flat plateaus outweigh noisy AA/edge transitions.
pub fn compute_plateau_weights(buf: &WorkingBuffer) -> Vec<f32> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut weights = vec![0.0f32; buf.len()];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let a = buf.alpha[idx];
            if a == 0 {
                continue;
            }
            let c = buf.pixel_oklab(idx);
            let mut max_grad = 0.0f32;
            if x + 1 < w && buf.alpha[idx + 1] > 0 {
                max_grad = max_grad.max(c.dist(buf.pixel_oklab(idx + 1)));
            }
            if y + 1 < h && buf.alpha[idx + w] > 0 {
                max_grad = max_grad.max(c.dist(buf.pixel_oklab(idx + w)));
            }
            let alpha_w = a as f32 / 255.0;
            let flat = 1.0 / (1.0 + max_grad * 32.0);
            weights[idx] = alpha_w * (0.04 + 0.96 * flat * flat);
        }
    }

    weights
}

/// Build an initial deterministic Oklab palette seed of at most `max_colors`.
pub fn seed_palette_wu(buf: &WorkingBuffer, weights: &[f32], max_colors: usize) -> Vec<Oklab> {
    let cap = max_colors.clamp(1, MAX_OPAQUE_PALETTE);
    let mut hist: BTreeMap<u32, HistBin> = BTreeMap::new();

    for (i, &w) in weights.iter().enumerate() {
        if w <= 0.0 || buf.alpha[i] == 0 {
            continue;
        }
        let lab = buf.pixel_oklab(i);
        if !lab.is_finite() {
            continue;
        }
        let key = bin_key(lab);
        let entry = hist.entry(key).or_default();
        let wf = w as f64;
        entry.weight += wf;
        entry.sum_l += lab.l as f64 * wf;
        entry.sum_a += lab.a as f64 * wf;
        entry.sum_b += lab.b as f64 * wf;
    }

    if hist.is_empty() {
        return Vec::new();
    }

    let initial_bins: Vec<(u32, HistBin)> = hist.into_iter().collect();
    finish_wu_boxes(initial_bins, cap)
}

/// Build an initial deterministic Oklab palette seed directly from pre-flattened histogram bins.
pub fn seed_palette_wu_from_bins(
    bins: &[crate::histogram_srgb::WeightedOklabBin],
    max_colors: usize,
) -> Vec<Oklab> {
    let cap = max_colors.clamp(1, MAX_OPAQUE_PALETTE);
    if bins.is_empty() {
        return Vec::new();
    }

    let mut initial_bins = Vec::with_capacity(bins.len());
    for (idx, b) in bins.iter().enumerate() {
        if b.weight <= 0.0 || !b.lab.is_finite() {
            continue;
        }
        initial_bins.push((
            idx as u32,
            HistBin {
                weight: b.weight,
                sum_l: b.lab.l as f64 * b.weight,
                sum_a: b.lab.a as f64 * b.weight,
                sum_b: b.lab.b as f64 * b.weight,
            },
        ));
    }
    finish_wu_boxes(initial_bins, cap)
}

fn finish_wu_boxes(initial_bins: Vec<(u32, HistBin)>, cap: usize) -> Vec<Oklab> {
    if initial_bins.is_empty() {
        return Vec::new();
    }
    if initial_bins.len() <= cap {
        return initial_bins.into_iter().map(|(_, b)| b.mean()).collect();
    }

    let mut boxes = vec![build_box(initial_bins)];
    while boxes.len() < cap {
        let Some((best_idx, _)) = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.bins.len() > 1 && b.variance > 1e-7)
            .max_by(|(_, a), (_, b)| a.variance.total_cmp(&b.variance))
        else {
            break;
        };

        let target = boxes.swap_remove(best_idx);
        let (left, right) = split_box(target);
        if left.is_empty() || right.is_empty() {
            let mut merged = left;
            merged.extend(right);
            boxes.push(build_box(merged));
            break;
        }
        boxes.push(build_box(left));
        boxes.push(build_box(right));
    }

    let mut palette: Vec<Oklab> = boxes.into_iter().map(|b| b.centroid).collect();
    palette.sort_by(|a, b| {
        a.l.total_cmp(&b.l)
            .then_with(|| a.a.total_cmp(&b.a))
            .then_with(|| a.b.total_cmp(&b.b))
    });
    palette
}

#[inline]
fn bin_key(lab: Oklab) -> u32 {
    let ql = (lab.l.clamp(0.0, 1.0) * 63.0 + 0.5) as u32;
    let qa = (((lab.a + 0.45) / 0.9).clamp(0.0, 1.0) * 63.0 + 0.5) as u32;
    let qb = (((lab.b + 0.45) / 0.9).clamp(0.0, 1.0) * 63.0 + 0.5) as u32;
    (ql << 12) | (qa << 6) | qb
}

fn build_box(bins: Vec<(u32, HistBin)>) -> ColorBox {
    let mut total_w = 0.0f64;
    let mut sum_l = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;

    for &(_, b) in &bins {
        total_w += b.weight;
        sum_l += b.sum_l;
        sum_a += b.sum_a;
        sum_b += b.sum_b;
    }

    let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 0.0 };
    let mean_l = sum_l * inv_w;
    let mean_a = sum_a * inv_w;
    let mean_b = sum_b * inv_w;

    let mut var_l = 0.0f64;
    let mut var_a = 0.0f64;
    let mut var_b = 0.0f64;
    for &(_, b) in &bins {
        let m = b.mean();
        let dl = m.l as f64 - mean_l;
        let da = m.a as f64 - mean_a;
        let db = m.b as f64 - mean_b;
        var_l += b.weight * dl * dl;
        var_a += b.weight * da * da;
        var_b += b.weight * db * db;
    }

    let (axis, split_val) = if var_l >= var_a && var_l >= var_b {
        (0u8, mean_l as f32)
    } else if var_a >= var_b {
        (1u8, mean_a as f32)
    } else {
        (2u8, mean_b as f32)
    };

    ColorBox {
        bins,
        total_weight: total_w,
        variance: var_l + var_a + var_b,
        axis,
        split_val,
        centroid: Oklab::new(mean_l as f32, mean_a as f32, mean_b as f32),
    }
}

type BinList = Vec<(u32, HistBin)>;

fn split_box(target: ColorBox) -> (BinList, BinList) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    let axis = target.axis;
    let split = target.split_val;
    let _ = target.total_weight;

    for (k, b) in target.bins {
        let m = b.mean();
        let val = match axis {
            0 => m.l,
            1 => m.a,
            _ => m.b,
        };
        if val <= split {
            left.push((k, b));
        } else {
            right.push((k, b));
        }
    }

    (left, right)
}
