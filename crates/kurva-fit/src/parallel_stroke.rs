//! Parallel-wall stroke fairing for double borders and ribbon outlines.

use kurva_types::{BezierSegment, Point2D, VectorGraph};

use crate::bezigon_energy::seg_valid;

const SAMPLES_PER_CHAIN: usize = 24;
const MIN_OVERLAP_FRAC: f64 = 0.60;
const MIN_SEP_PX: f64 = 1.5;
const MAX_SEP_PX: f64 = 10.0;
const MAX_REL_STD: f64 = 0.15;
const MIN_OPPOSING_DOT: f64 = -0.85;
const MAX_HANDLE_SHIFT: f64 = 0.45;
const G1_COS_THRESHOLD: f64 = 0.90;
const EPS: f64 = 1.0e-9;

struct ChainSamples {
    pts: Vec<Point2D<f64>>,
    normals: Vec<Point2D<f64>>,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

/// Detects opposing parallel-wall `GraphChain` pairs (`dot(n1, n2) < -0.85`,
/// overlap >= 60%, mean separation in `[1.5, 10.0]` px, relative std < 15%)
/// and co-fairs interior Bezier control points toward their common medial offset.
pub(crate) fn fair_parallel_strokes(graph: &mut VectorGraph) {
    let n_chains = graph.chains.len();
    if n_chains < 2 || graph.upscale_factor > 1 {
        return;
    }

    let sampled: Vec<Option<ChainSamples>> = graph
        .chains
        .iter()
        .map(|c| {
            let chord_sum: f64 = c.segments.iter().map(|s| s.p0.distance(s.p3)).sum();
            (!c.primitives.is_empty() || c.segments.len() < 2 || chord_sum < 8.0)
                .then_some(())
                .map_or_else(|| Some(sample_chain(&c.segments)), |_| None)
        })
        .collect();

    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..n_chains {
        let Some(si) = sampled[i].as_ref() else {
            continue;
        };
        let mut best: Option<(usize, f64, f64)> = None;
        for (j, sj_opt) in sampled.iter().enumerate().skip(i + 1) {
            let Some(sj) = sj_opt.as_ref() else {
                continue;
            };
            if !bbox_near(si, sj, MAX_SEP_PX + 1.0) {
                continue;
            }
            if let Some((d_mean, overlap)) = evaluate_parallel_pair(si, sj) {
                if best.is_none_or(|(_, _, best_ov)| overlap > best_ov) {
                    best = Some((j, d_mean, overlap));
                }
            }
        }
        if let Some((j, d_mean, _)) = best {
            pairs.push((i, j, d_mean));
        }
    }

    for (i, j, d_mean) in pairs {
        let (snap_i, snap_j) = (
            graph.chains[i].segments.clone(),
            graph.chains[j].segments.clone(),
        );
        if let (Some(si), Some(sj)) = (sampled[i].as_ref(), sampled[j].as_ref()) {
            cofair_chain_against(&mut graph.chains[i].segments, &snap_i, sj, d_mean);
            cofair_chain_against(&mut graph.chains[j].segments, &snap_j, si, d_mean);
        }
    }
}

fn sample_chain(segments: &[BezierSegment]) -> ChainSamples {
    let mut pts = Vec::with_capacity(SAMPLES_PER_CHAIN);
    let mut normals = Vec::with_capacity(SAMPLES_PER_CHAIN);
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    let m = segments.len();

    for k in 0..SAMPLES_PER_CHAIN {
        let scaled = ((k as f64 + 0.5) / SAMPLES_PER_CHAIN as f64) * m as f64;
        let seg_idx = (scaled.floor() as usize).min(m - 1);
        let t = (scaled - seg_idx as f64).clamp(0.0, 1.0);
        let p = segments[seg_idx].sample(t);
        let n = seg_unit_normal(segments[seg_idx], t);
        (min_x, max_x) = (min_x.min(p.x), max_x.max(p.x));
        (min_y, max_y) = (min_y.min(p.y), max_y.max(p.y));
        pts.push(p);
        normals.push(n);
    }
    ChainSamples {
        pts,
        normals,
        min_x,
        max_x,
        min_y,
        max_y,
    }
}

fn seg_unit_normal(s: BezierSegment, t: f64) -> Point2D<f64> {
    let mt = 1.0 - t;
    let tx = 3.0 * mt * mt * (s.p1.x - s.p0.x)
        + 6.0 * mt * t * (s.p2.x - s.p1.x)
        + 3.0 * t * t * (s.p3.x - s.p2.x);
    let ty = 3.0 * mt * mt * (s.p1.y - s.p0.y)
        + 6.0 * mt * t * (s.p2.y - s.p1.y)
        + 3.0 * t * t * (s.p3.y - s.p2.y);
    let len = (tx * tx + ty * ty).sqrt();
    if len <= EPS {
        Point2D::new(0.0, 1.0)
    } else {
        Point2D::new(-ty / len, tx / len)
    }
}

fn bbox_near(a: &ChainSamples, b: &ChainSamples, pad: f64) -> bool {
    a.max_x + pad >= b.min_x
        && b.max_x + pad >= a.min_x
        && a.max_y + pad >= b.min_y
        && b.max_y + pad >= a.min_y
}

fn evaluate_parallel_pair(a: &ChainSamples, b: &ChainSamples) -> Option<(f64, f64)> {
    let dists: Vec<f64> = a
        .pts
        .iter()
        .zip(a.normals.iter())
        .filter_map(|(pa, na)| nearest_opposing(*pa, *na, b).map(|(d, _)| d))
        .collect();
    let ov_a = dists.len() as f64 / a.pts.len().max(1) as f64;
    if ov_a < MIN_OVERLAP_FRAC || dists.is_empty() {
        return None;
    }
    let matched_b = b
        .pts
        .iter()
        .zip(b.normals.iter())
        .filter(|(pb, nb)| nearest_opposing(**pb, **nb, a).is_some())
        .count();
    let ov_b = matched_b as f64 / b.pts.len().max(1) as f64;
    if ov_b < MIN_OVERLAP_FRAC {
        return None;
    }
    let mean = dists.iter().sum::<f64>() / dists.len() as f64;
    if !(MIN_SEP_PX..=MAX_SEP_PX).contains(&mean) {
        return None;
    }
    let var = dists.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / dists.len() as f64;
    let rel_std = var.sqrt() / mean.max(EPS);
    (rel_std.is_finite() && rel_std < MAX_REL_STD).then_some((mean, ov_a.min(ov_b)))
}

fn nearest_opposing(
    p: Point2D<f64>,
    n: Point2D<f64>,
    other: &ChainSamples,
) -> Option<(f64, Point2D<f64>)> {
    let mut best_d2 = MAX_SEP_PX * MAX_SEP_PX;
    let mut best_pt = None;
    for (q, nq) in other.pts.iter().zip(other.normals.iter()) {
        if n.x * nq.x + n.y * nq.y >= MIN_OPPOSING_DOT {
            continue;
        }
        let d2 = p.distance_squared(*q);
        if d2 < best_d2 && d2 >= MIN_SEP_PX * MIN_SEP_PX {
            best_d2 = d2;
            best_pt = Some(*q);
        }
    }
    best_pt.map(|q| (best_d2.sqrt(), q))
}

fn cofair_chain_against(
    segments: &mut [BezierSegment],
    snap: &[BezierSegment],
    other: &ChainSamples,
    d_mean: f64,
) {
    let m = segments.len();
    for k in 0..m {
        let mut cand = snap[k];
        cand.p1 = shift_toward_offset(snap[k].p1, other, d_mean);
        cand.p2 = shift_toward_offset(snap[k].p2, other, d_mean);
        if seg_valid(&cand) {
            segments[k].p1 = cand.p1;
            segments[k].p2 = cand.p2;
        }
    }
    for k in 1..m {
        if !is_g1_smooth(&snap[k - 1], &snap[k]) {
            continue;
        }
        let new_knot = shift_toward_offset(snap[k].p0, other, d_mean);
        let (mut prev, mut curr) = (segments[k - 1], segments[k]);
        prev.p3 = new_knot;
        curr.p0 = new_knot;
        if seg_valid(&prev) && seg_valid(&curr) {
            segments[k - 1].p3 = new_knot;
            segments[k].p0 = new_knot;
        }
    }
}

fn shift_toward_offset(pt: Point2D<f64>, other: &ChainSamples, d_mean: f64) -> Point2D<f64> {
    let mut best_d2 = (MAX_SEP_PX + 2.0).powi(2);
    let mut best_q = None;
    for &q in &other.pts {
        let d2 = pt.distance_squared(q);
        if d2 < best_d2 && d2 > EPS {
            best_d2 = d2;
            best_q = Some(q);
        }
    }
    let Some(q) = best_q else {
        return pt;
    };
    let d = best_d2.sqrt();
    let target = Point2D::new(
        q.x + d_mean * (pt.x - q.x) / d,
        q.y + d_mean * (pt.y - q.y) / d,
    );
    let (dx, dy) = (0.5 * (target.x - pt.x), 0.5 * (target.y - pt.y));
    let shift = (dx * dx + dy * dy).sqrt();
    if !shift.is_finite() || shift <= EPS {
        return pt;
    }
    let scale = (MAX_HANDLE_SHIFT / shift).min(1.0);
    Point2D::new(pt.x + dx * scale, pt.y + dy * scale)
}

fn is_g1_smooth(a: &BezierSegment, b: &BezierSegment) -> bool {
    let (t1x, t1y) = (a.p3.x - a.p2.x, a.p3.y - a.p2.y);
    let (t2x, t2y) = (b.p1.x - b.p0.x, b.p1.y - b.p0.y);
    let (l1, l2) = (
        (t1x * t1x + t1y * t1y).sqrt(),
        (t2x * t2x + t2y * t2y).sqrt(),
    );
    l1 > EPS && l2 > EPS && (t1x * t2x + t1y * t2y) / (l1 * l2) >= G1_COS_THRESHOLD
}
