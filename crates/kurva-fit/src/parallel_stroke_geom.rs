//! Sampling and opposing-normal pair evaluation for parallel-wall stroke fairing.

use kurva_types::{BezierSegment, Point2D};

const SAMPLES_PER_CHAIN: usize = 24;
const MIN_OVERLAP_FRAC: f64 = 0.60;
const MIN_SEP_PX: f64 = 1.5;
pub(crate) const MAX_SEP_PX: f64 = 10.0;
const MAX_REL_STD: f64 = 0.15;
const MIN_OPPOSING_DOT: f64 = -0.85;
const BUCKET_CELL_PX: f64 = 32.0;
const EPS: f64 = 1.0e-9;

pub(crate) struct ChainSamples {
    pub pts: Vec<Point2D<f64>>,
    pub normals: Vec<Point2D<f64>>,
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
}

pub(crate) fn bucket_key(s: &ChainSamples) -> (i64, i64) {
    (
        ((0.5 * (s.min_x + s.max_x)) / BUCKET_CELL_PX).floor() as i64,
        ((0.5 * (s.min_y + s.max_y)) / BUCKET_CELL_PX).floor() as i64,
    )
}

pub(crate) fn sample_chain(segments: &[BezierSegment]) -> ChainSamples {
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

pub(crate) fn bbox_near(a: &ChainSamples, b: &ChainSamples, pad: f64) -> bool {
    a.max_x + pad >= b.min_x
        && b.max_x + pad >= a.min_x
        && a.max_y + pad >= b.min_y
        && b.max_y + pad >= a.min_y
}

pub(crate) fn evaluate_parallel_pair(a: &ChainSamples, b: &ChainSamples) -> Option<(f64, f64)> {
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
