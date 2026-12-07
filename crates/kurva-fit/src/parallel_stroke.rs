//! Parallel-wall stroke fairing for double borders and ribbon outlines.

use std::collections::BTreeMap;

use kurva_types::{BezierSegment, Point2D, VectorGraph};

use crate::parallel_stroke_geom::{
    bbox_near, bucket_key, evaluate_parallel_pair, has_adjacent_or_pair_crossing,
    is_valid_shifted_segment, sample_chain, ChainSamples, MAX_SEP_PX,
};

const MAX_HANDLE_SHIFT: f64 = 0.45;
const G1_COS_THRESHOLD: f64 = 0.90;
const MAX_CANDIDATES: usize = 32;
const EPS: f64 = 1.0e-9;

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
            let mean_seg = chord_sum / c.segments.len().max(1) as f64;
            (!c.primitives.is_empty() || c.segments.len() < 2 || chord_sum < 8.0 || mean_seg < 1.8)
                .then_some(())
                .map_or_else(|| Some(sample_chain(&c.segments)), |_| None)
        })
        .collect();

    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (idx, s_opt) in sampled.iter().enumerate() {
        if let Some(s) = s_opt {
            buckets.entry(bucket_key(s)).or_default().push(idx);
        }
    }

    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut cands = Vec::with_capacity(MAX_CANDIDATES);
    for (i, si_opt) in sampled.iter().enumerate() {
        let Some(si) = si_opt.as_ref() else {
            continue;
        };
        let (bx, by) = bucket_key(si);
        cands.clear();
        for dy in -1..=1_i64 {
            for dx in -1..=1_i64 {
                if let Some(list) = buckets.get(&(bx + dx, by + dy)) {
                    for &j in list {
                        if j > i && cands.len() < MAX_CANDIDATES {
                            cands.push(j);
                        }
                    }
                }
            }
        }
        cands.sort_unstable();
        let mut best: Option<(usize, f64, f64)> = None;
        for &j in &cands {
            let Some(sj) = sampled[j].as_ref() else {
                continue;
            };
            if bbox_near(si, sj, MAX_SEP_PX + 1.0) {
                if let Some((d_mean, overlap)) = evaluate_parallel_pair(si, sj) {
                    if best.is_none_or(|(_, _, best_ov)| overlap > best_ov) {
                        best = Some((j, d_mean, overlap));
                    }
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
        if is_valid_shifted_segment(&cand)
            && !has_adjacent_or_pair_crossing(segments, k, &cand, Some(other))
        {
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
        if is_valid_shifted_segment(&prev)
            && is_valid_shifted_segment(&curr)
            && !has_adjacent_or_pair_crossing(segments, k - 1, &prev, Some(other))
            && !has_adjacent_or_pair_crossing(segments, k, &curr, Some(other))
        {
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
