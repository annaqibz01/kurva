//! Selective regional bilateral symmetry snapping for fitted [`VectorGraph`] Beziers.

use kurva_types::{BezierSegment, IndexedRaster, Point2D, VectorGraph};

use crate::bezigon_energy::seg_valid;
use crate::curve::reverse_segment;
use crate::symmetry_snap_axis::estimate_axis;

const MAX_HAUSDORFF_PX: f64 = 2.5;
const SAMPLES_PER_CHAIN: usize = 20;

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
    let sampled: Vec<Vec<Point2D<f64>>> = graph
        .chains
        .iter()
        .map(|c| {
            let chord_sum: f64 = c.segments.iter().map(|s| s.p0.distance(s.p3)).sum();
            if !c.primitives.is_empty() || chord_sum < 6.0 {
                Vec::new()
            } else {
                sample_segments(&c.segments, SAMPLES_PER_CHAIN)
            }
        })
        .collect();

    let mut matched = vec![false; n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        if matched[i] || sampled[i].len() < 2 {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for j in i..n {
            if matched[j]
                || sampled[j].len() < 2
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
        if seg_valid(&cand) {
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
        if seg_valid(&avg_i) && seg_valid(&avg_j) {
            out_i[k] = avg_i;
            out_j[jk] = avg_j;
        }
    }
    (out_i, out_j)
}

fn sync_segment_endpoints(graph: &mut VectorGraph) {
    for chain in &graph.chains {
        if graph.nodes[chain.start_node].valence < 3 {
            if let Some(first) = chain.segments.first() {
                graph.nodes[chain.start_node].pos = first.p0;
            }
        }
        if graph.nodes[chain.end_node].valence < 3 {
            if let Some(last) = chain.segments.last() {
                graph.nodes[chain.end_node].pos = last.p3;
            }
        }
    }
    for chain in &mut graph.chains {
        let (s_pos, e_pos) = (
            graph.nodes[chain.start_node].pos,
            graph.nodes[chain.end_node].pos,
        );
        if let Some(first) = chain.segments.first_mut() {
            first.p0 = s_pos;
        }
        if let Some(last) = chain.segments.last_mut() {
            last.p3 = e_pos;
        }
    }
}
