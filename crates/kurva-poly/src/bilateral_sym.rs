//! Selective regional bilateral symmetry solver for [`VectorGraph`].

use std::collections::BTreeMap;

use kurva_types::{Point2D, VectorGraph};

use crate::bilateral_sym_axis::estimate_symmetry_axis;

const MAX_HAUSDORFF_PX: f64 = 2.5;
const RESAMPLE_N: usize = 20;
const BUCKET_PX: f64 = 8.0;
const MAX_CANDIDATES: usize = 32;

/// Applies selective regional bilateral symmetry to chains whose mirrored
/// symmetric Hausdorff distance across `x_sym` is `<= 2.5 px`.
pub(crate) fn apply_selective_bilateral_symmetry(graph: &mut VectorGraph) {
    if graph.upscale_factor > 1 {
        return;
    }
    let Some(x_sym) = estimate_symmetry_axis(graph) else {
        return;
    };
    let n = graph.chains.len();
    let mut keys = Vec::with_capacity(n);
    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    let resampled: Vec<Vec<Point2D<f64>>> = graph
        .chains
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let len: f64 = c.samples.windows(2).map(|w| w[0].distance(w[1])).sum();
            let segs = c.samples.len().saturating_sub(1).max(1) as f64;
            if len < 6.0 || (len / segs) < 1.8 {
                keys.push((0, 0));
                Vec::new()
            } else {
                let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
                for p in &c.samples {
                    (min_y, max_y) = (min_y.min(p.y), max_y.max(p.y));
                }
                let key = (
                    ((0.5 * (min_y + max_y)) / BUCKET_PX).floor() as i64,
                    (len / BUCKET_PX).floor() as i64,
                );
                keys.push(key);
                buckets.entry(key).or_default().push(idx);
                resample_polyline(&c.samples, RESAMPLE_N)
            }
        })
        .collect();

    let mut matched = vec![false; n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut cands = Vec::with_capacity(MAX_CANDIDATES);
    for i in 0..n {
        if matched[i] || resampled[i].len() < 2 {
            continue;
        }
        let (by, bl) = keys[i];
        cands.clear();
        for dy in -1..=1_i64 {
            for dl in -1..=1_i64 {
                if let Some(list) = buckets.get(&(by + dy, bl + dl)) {
                    for &j in list {
                        if j >= i && !matched[j] && cands.len() < MAX_CANDIDATES {
                            cands.push(j);
                        }
                    }
                }
            }
        }
        cands.sort_unstable();
        let mut best: Option<(usize, f64)> = None;
        for &j in &cands {
            if resampled[j].len() < 2
                || (i == j && graph.chains[i].start_node == graph.chains[i].end_node)
            {
                continue;
            }
            let h = mirrored_hausdorff(&resampled[i], &resampled[j], x_sym);
            if h <= MAX_HAUSDORFF_PX && best.is_none_or(|(_, bh)| h < bh) {
                best = Some((j, h));
            }
        }
        if let Some((j, _)) = best {
            matched[i] = true;
            matched[j] = true;
            pairs.push((i, j));
        }
    }

    for (i, j) in pairs {
        if i == j {
            symmetrize_self_chain(graph, i, x_sym);
        } else {
            symmetrize_chain_pair(graph, i, j, x_sym);
        }
    }
    sync_node_endpoints(graph);
}

#[inline]
fn reflect_pt(p: Point2D<f64>, x_sym: f64) -> Point2D<f64> {
    Point2D::new(2.0 * x_sym - p.x, p.y)
}

fn resample_polyline(pts: &[Point2D<f64>], count: usize) -> Vec<Point2D<f64>> {
    if pts.len() < 2 || count < 2 {
        return pts.to_vec();
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        cum.push(cum.last().copied().unwrap_or(0.0) + w[0].distance(w[1]));
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1.0e-9 {
        return vec![pts[0]; count];
    }
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let target = total * (k as f64 / (count - 1) as f64);
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < target {
            seg += 1;
        }
        let t = ((target - cum[seg]) / (cum[seg + 1] - cum[seg]).max(1.0e-9)).clamp(0.0, 1.0);
        out.push(Point2D::new(
            pts[seg].x + t * (pts[seg + 1].x - pts[seg].x),
            pts[seg].y + t * (pts[seg + 1].y - pts[seg].y),
        ));
    }
    out
}

fn mirrored_hausdorff(a: &[Point2D<f64>], b: &[Point2D<f64>], x_sym: f64) -> f64 {
    let d_ab = a
        .iter()
        .map(|&p| {
            b.iter()
                .map(|&q| reflect_pt(p, x_sym).distance(q))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    let d_ba = b
        .iter()
        .map(|&q| {
            a.iter()
                .map(|&p| reflect_pt(q, x_sym).distance(p))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    d_ab.max(d_ba)
}

fn symmetrize_self_chain(graph: &mut VectorGraph, idx: usize, x_sym: f64) {
    let orig = graph.chains[idx].samples.clone();
    let n = orig.len();
    for k in 0..(n / 2) {
        let rk = n - 1 - k;
        let avg = Point2D::new(
            0.5 * (orig[k].x + reflect_pt(orig[rk], x_sym).x),
            0.5 * (orig[k].y + orig[rk].y),
        );
        if avg.x.is_finite() && avg.y.is_finite() {
            graph.chains[idx].samples[k] = avg;
            graph.chains[idx].samples[rk] = reflect_pt(avg, x_sym);
        }
    }
    if n % 2 == 1 {
        graph.chains[idx].samples[n / 2].x = x_sym;
    }
}

fn symmetrize_chain_pair(graph: &mut VectorGraph, i: usize, j: usize, x_sym: f64) {
    let (orig_i, orig_j) = (
        graph.chains[i].samples.clone(),
        graph.chains[j].samples.clone(),
    );
    if orig_i.len() != orig_j.len() || orig_i.len() < 2 {
        return;
    }
    let m = orig_i.len();
    let fwd_err: f64 = orig_i
        .iter()
        .zip(orig_j.iter())
        .map(|(&a, &b)| reflect_pt(a, x_sym).distance_squared(b))
        .sum();
    let rev_err: f64 = orig_i
        .iter()
        .zip(orig_j.iter().rev())
        .map(|(&a, &b)| reflect_pt(a, x_sym).distance_squared(b))
        .sum();
    let rev = rev_err < fwd_err;
    for k in 0..m {
        let jk = if rev { m - 1 - k } else { k };
        let rj = reflect_pt(orig_j[jk], x_sym);
        let avg = Point2D::new(0.5 * (orig_i[k].x + rj.x), 0.5 * (orig_i[k].y + rj.y));
        if avg.x.is_finite() && avg.y.is_finite() {
            graph.chains[i].samples[k] = avg;
            graph.chains[j].samples[jk] = reflect_pt(avg, x_sym);
        }
    }
}

fn sync_node_endpoints(graph: &mut VectorGraph) {
    for chain in &graph.chains {
        if graph.nodes[chain.start_node].valence < 3 {
            if let Some(&first) = chain.samples.first() {
                graph.nodes[chain.start_node].pos = first;
            }
        }
        if graph.nodes[chain.end_node].valence < 3 {
            if let Some(&last) = chain.samples.last() {
                graph.nodes[chain.end_node].pos = last;
            }
        }
    }
    for chain in &mut graph.chains {
        let (s_pos, e_pos) = (
            graph.nodes[chain.start_node].pos,
            graph.nodes[chain.end_node].pos,
        );
        if let Some(first) = chain.samples.first_mut() {
            *first = s_pos;
        }
        if let Some(last) = chain.samples.last_mut() {
            *last = e_pos;
        }
    }
}
