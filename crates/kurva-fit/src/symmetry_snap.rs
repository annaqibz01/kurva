//! Selective regional bilateral symmetry snapping for fitted [`VectorGraph`] Beziers.

use std::collections::BTreeMap;

use kurva_types::{BezierSegment, IndexedRaster, Point2D, VectorGraph};

use crate::curve::reverse_segment;
use crate::parallel_stroke_geom::{has_adjacent_or_pair_crossing, is_valid_shifted_segment};
use crate::symmetry_snap_axis::{estimate_axis, sync_segment_endpoints};

const MAX_HAUSDORFF_PX: f64 = 2.5;
const SAMPLES_PER_CHAIN: usize = 20;
const BUCKET_PX: f64 = 8.0;
const MAX_CANDIDATES: usize = 32;

/// Estimates `x = x_sym` from `IndexedRaster` Oklab luminance (or `VectorGraph`
/// fallback) and symmetrizes matched `GraphChain` Bezier segments (`H <= 2.5 px`).
pub(crate) fn snap_bilateral_symmetry(graph: &mut VectorGraph, raster: Option<&IndexedRaster>) {
    if graph.upscale_factor > 1 {
        return;
    }
    let Some(x_sym) = estimate_axis(graph, raster) else {
        return;
    };
    let n = graph.chains.len();
    let mut keys = Vec::with_capacity(n);
    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    let sampled: Vec<Vec<Point2D<f64>>> = graph
        .chains
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let chord_sum: f64 = c.segments.iter().map(|s| s.p0.distance(s.p3)).sum();
            let mean_seg = chord_sum / c.segments.len().max(1) as f64;
            if !c.primitives.is_empty() || chord_sum < 6.0 || mean_seg < 1.8 {
                keys.push((0, 0));
                Vec::new()
            } else {
                let pts = sample_segments(&c.segments, SAMPLES_PER_CHAIN);
                let (min_y, max_y) = pts
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
                        (a.min(p.y), b.max(p.y))
                    });
                let key = (
                    ((0.5 * (min_y + max_y)) / BUCKET_PX).floor() as i64,
                    (chord_sum / BUCKET_PX).floor() as i64,
                );
                keys.push(key);
                buckets.entry(key).or_default().push(idx);
                pts
            }
        })
        .collect();

    let mut matched = vec![false; n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut cands = Vec::with_capacity(MAX_CANDIDATES);
    for i in 0..n {
        if matched[i] || sampled[i].len() < 2 {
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
            if sampled[j].len() < 2
                || (i == j && graph.chains[i].start_node == graph.chains[i].end_node)
            {
                continue;
            }
            let h = mirrored_hausdorff(&sampled[i], &sampled[j], x_sym);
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
            symmetrize_self_segs(&mut graph.chains[i].segments, x_sym);
        } else {
            let (si, sj) = (
                graph.chains[i].segments.clone(),
                graph.chains[j].segments.clone(),
            );
            let (ni, nj) = symmetrize_pair_segs(&si, &sj, x_sym);
            graph.chains[i].segments = ni;
            graph.chains[j].segments = nj;
        }
    }
    sync_segment_endpoints(graph);
}

#[inline]
fn reflect_pt(p: Point2D<f64>, x_sym: f64) -> Point2D<f64> {
    Point2D::new(2.0 * x_sym - p.x, p.y)
}

#[inline]
fn reflect_seg(s: BezierSegment, x_sym: f64) -> BezierSegment {
    BezierSegment {
        p0: reflect_pt(s.p0, x_sym),
        p1: reflect_pt(s.p1, x_sym),
        p2: reflect_pt(s.p2, x_sym),
        p3: reflect_pt(s.p3, x_sym),
    }
}

#[inline]
fn avg_seg(a: BezierSegment, b: BezierSegment) -> BezierSegment {
    let avg = |u: Point2D<f64>, v: Point2D<f64>| Point2D::new(0.5 * (u.x + v.x), 0.5 * (u.y + v.y));
    BezierSegment {
        p0: avg(a.p0, b.p0),
        p1: avg(a.p1, b.p1),
        p2: avg(a.p2, b.p2),
        p3: avg(a.p3, b.p3),
    }
}

fn sample_segments(segs: &[BezierSegment], count: usize) -> Vec<Point2D<f64>> {
    if segs.is_empty() || count < 2 {
        return Vec::new();
    }
    let m = segs.len();
    (0..count)
        .map(|k| {
            let scaled = (k as f64 / (count - 1) as f64) * m as f64;
            let idx = (scaled.floor() as usize).min(m - 1);
            segs[idx].sample((scaled - idx as f64).clamp(0.0, 1.0))
        })
        .collect()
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

fn symmetrize_self_segs(segs: &mut [BezierSegment], x_sym: f64) {
    let orig = segs.to_vec();
    let m = orig.len();
    for k in 0..m {
        let cand = avg_seg(
            orig[k],
            reflect_seg(reverse_segment(orig[m - 1 - k]), x_sym),
        );
        if is_valid_shifted_segment(&cand) && !has_adjacent_or_pair_crossing(segs, k, &cand, None) {
            segs[k] = cand;
        }
    }
}

fn symmetrize_pair_segs(
    si: &[BezierSegment],
    sj: &[BezierSegment],
    x_sym: f64,
) -> (Vec<BezierSegment>, Vec<BezierSegment>) {
    if si.len() != sj.len() || si.is_empty() {
        return (si.to_vec(), sj.to_vec());
    }
    let m = si.len();
    let fwd_err: f64 = si
        .iter()
        .zip(sj.iter())
        .map(|(a, b)| reflect_pt(a.p0, x_sym).distance_squared(b.p0))
        .sum();
    let rev_err: f64 = si
        .iter()
        .zip(sj.iter().rev())
        .map(|(a, b)| reflect_pt(a.p0, x_sym).distance_squared(b.p3))
        .sum();
    let rev = rev_err < fwd_err;
    let (mut out_i, mut out_j) = (si.to_vec(), sj.to_vec());
    for k in 0..m {
        let jk = if rev { m - 1 - k } else { k };
        let b_mir = if rev {
            reflect_seg(reverse_segment(sj[jk]), x_sym)
        } else {
            reflect_seg(sj[jk], x_sym)
        };
        let avg_i = avg_seg(si[k], b_mir);
        let avg_j = if rev {
            reverse_segment(reflect_seg(avg_i, x_sym))
        } else {
            reflect_seg(avg_i, x_sym)
        };
        if is_valid_shifted_segment(&avg_i)
            && is_valid_shifted_segment(&avg_j)
            && !has_adjacent_or_pair_crossing(&out_i, k, &avg_i, None)
            && !has_adjacent_or_pair_crossing(&out_j, jk, &avg_j, None)
        {
            out_i[k] = avg_i;
            out_j[jk] = avg_j;
        }
    }
    (out_i, out_j)
}
