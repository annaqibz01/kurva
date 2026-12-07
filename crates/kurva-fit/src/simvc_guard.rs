//! Anti-self-intersection barrier guards, handle straightening, and 2-opt uncrossing.

use kurva_types::{BezierSegment, GraphChain, Point2D, VectorGraph};

use crate::curve::reverse_segment;
use crate::simvc::clamp_handle_ratio;

/// Detect whether a single cubic Bezier has an interior self-intersection loop.
pub(crate) fn cubic_has_self_intersection_loop(seg: &BezierSegment) -> bool {
    let ax = seg.p3.x - 3.0 * seg.p2.x + 3.0 * seg.p1.x - seg.p0.x;
    let ay = seg.p3.y - 3.0 * seg.p2.y + 3.0 * seg.p1.y - seg.p0.y;
    let bx = 3.0 * (seg.p2.x - 2.0 * seg.p1.x + seg.p0.x);
    let by = 3.0 * (seg.p2.y - 2.0 * seg.p1.y + seg.p0.y);
    let cx = 3.0 * (seg.p1.x - seg.p0.x);
    let cy = 3.0 * (seg.p1.y - seg.p0.y);

    let d1 = ax * by - ay * bx;
    let d2 = ax * cy - ay * cx;
    let d3 = bx * cy - by * cx;
    let disc = 3.0 * d2 * d2 - 4.0 * d1 * d3;
    if d1.abs() > 1.0e-9 && disc < -1.0e-12 {
        let root = (-disc / 3.0).sqrt();
        let t1 = (d2 - root) / (2.0 * d1);
        let t2 = (d2 + root) / (2.0 * d1);
        if (-0.02..=1.02).contains(&t1) && (-0.02..=1.02).contains(&t2) && (t1 - t2).abs() > 1.0e-5
        {
            return true;
        }
    }

    let mut pts = [Point2D::new(0.0, 0.0); 9];
    for (k, slot) in pts.iter_mut().enumerate() {
        *slot = seg.sample(k as f64 / 8.0);
    }
    for i in 0..8 {
        for j in (i + 2)..8 {
            if segments_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]) {
                return true;
            }
        }
    }
    false
}

/// Check if two segments self-intersect (either individually or against each other).
pub(crate) fn pair_self_intersects(a: &BezierSegment, b: &BezierSegment) -> bool {
    if cubic_has_self_intersection_loop(a) || cubic_has_self_intersection_loop(b) {
        return true;
    }
    let mut chords = [(Point2D::new(0.0, 0.0), Point2D::new(0.0, 0.0)); 8];
    let mut len = 0usize;
    for seg in [a, b] {
        let pts = [
            seg.p0,
            seg.sample(0.25),
            seg.sample(0.5),
            seg.sample(0.75),
            seg.p3,
        ];
        for w in pts.windows(2) {
            if w[0].distance(w[1]) > 1.0e-9 && len < chords.len() {
                chords[len] = (w[0], w[1]);
                len += 1;
            }
        }
    }
    for i in 0..len {
        for j in (i + 2)..len {
            if segments_intersect(chords[i].0, chords[i].1, chords[j].0, chords[j].1) {
                return true;
            }
        }
    }
    false
}

/// Remove intra-chain self-intersections via loop damping, straightening, and 2-opt uncrossing.
pub(crate) fn sanitize_chain_self_intersections(chain: &mut GraphChain) {
    if !chain.primitives.is_empty() || chain.segments.is_empty() {
        return;
    }
    for seg in &mut chain.segments {
        clamp_handle_ratio(seg);
        if cubic_has_self_intersection_loop(seg) {
            straighten_segment(seg);
        }
    }
    for pass in 0..8 {
        let chords = collect_chain_chords(&chain.segments);
        let n = chords.len();
        let mut found = None;
        'outer: for i in 0..n {
            for j in (i + 2)..n {
                if (i == 0 && j + 1 == n)
                    || !segments_intersect(chords[i].1, chords[i].2, chords[j].1, chords[j].2)
                {
                    continue;
                }
                found = Some((chords[i].0, chords[j].0));
                break 'outer;
            }
        }
        let Some((si, sj)) = found else { break };
        if pass == 0 || si == sj {
            let prev_i = chain.segments[si];
            let prev_j = chain.segments[sj];
            straighten_segment(&mut chain.segments[si]);
            straighten_segment(&mut chain.segments[sj]);
            if chain.segments[si] == prev_i && chain.segments[sj] == prev_j && si + 1 == sj {
                let p0_i = chain.segments[si].p0;
                let p3_j = chain.segments[sj].p3;
                chain.segments[si] = straight_seg(p0_i, p3_j);
                chain.segments[sj] = straight_seg(p3_j, p3_j);
            }
        } else if si + 1 < sj {
            let (p0_i, p3_i) = (chain.segments[si].p0, chain.segments[si].p3);
            let (p0_j, p3_j) = (chain.segments[sj].p0, chain.segments[sj].p3);
            chain.segments[si] = straight_seg(p0_i, p0_j);
            chain.segments[sj] = straight_seg(p3_i, p3_j);
            chain.segments[(si + 1)..sj].reverse();
            for s in &mut chain.segments[(si + 1)..sj] {
                *s = reverse_segment(*s);
            }
        } else if si + 1 == sj {
            let p0_i = chain.segments[si].p0;
            let p3_j = chain.segments[sj].p3;
            chain.segments[si] = straight_seg(p0_i, p3_j);
            chain.segments[sj] = straight_seg(p3_j, p3_j);
        }
    }
}

/// Remove any remaining self-intersections across closed region outer/hole cycles.
pub(crate) fn sanitize_graph_self_intersections(graph: &mut VectorGraph) {
    for r_idx in 0..graph.regions.len() {
        let mut cycles = vec![graph.regions[r_idx].outer.clone()];
        cycles.extend(graph.regions[r_idx].holes.iter().cloned());
        for cycle in cycles {
            for pass in 0..16 {
                let mut chords: Vec<(usize, usize, Point2D<f64>, Point2D<f64>)> = Vec::new();
                for dref in &cycle {
                    let Some(ch) = graph.chains.get(dref.chain_id) else {
                        continue;
                    };
                    let count = ch.segments.len();
                    for idx in 0..count {
                        let si = if dref.reversed { count - 1 - idx } else { idx };
                        let seg = if dref.reversed {
                            reverse_segment(ch.segments[si])
                        } else {
                            ch.segments[si]
                        };
                        let pts = [
                            seg.p0,
                            seg.sample(0.25),
                            seg.sample(0.5),
                            seg.sample(0.75),
                            seg.p3,
                        ];
                        for w in pts.windows(2) {
                            if w[0].distance(w[1]) > 1.0e-9 {
                                chords.push((dref.chain_id, si, w[0], w[1]));
                            }
                        }
                    }
                }
                let n = chords.len();
                let mut changed = false;
                'search: for i in 0..n {
                    for j in (i + 2)..n {
                        if (i == 0 && j + 1 == n)
                            || !segments_intersect(
                                chords[i].2,
                                chords[i].3,
                                chords[j].2,
                                chords[j].3,
                            )
                        {
                            continue;
                        }
                        let (ci, si) = (chords[i].0, chords[i].1);
                        let (cj, sj) = (chords[j].0, chords[j].1);
                        let (lo, hi) = if si <= sj { (si, sj) } else { (sj, si) };
                        let both_straight = graph
                            .chains
                            .get(ci)
                            .and_then(|c| c.segments.get(si))
                            .is_some_and(is_straight_seg)
                            && graph
                                .chains
                                .get(cj)
                                .and_then(|c| c.segments.get(sj))
                                .is_some_and(is_straight_seg);
                        if (pass > 0 || both_straight) && ci == cj && lo + 1 < hi {
                            if let Some(ch) = graph.chains.get_mut(ci) {
                                let (p0_lo, p3_lo) = (ch.segments[lo].p0, ch.segments[lo].p3);
                                let (p0_hi, p3_hi) = (ch.segments[hi].p0, ch.segments[hi].p3);
                                ch.segments[lo] = straight_seg(p0_lo, p0_hi);
                                ch.segments[hi] = straight_seg(p3_lo, p3_hi);
                                ch.segments[(lo + 1)..hi].reverse();
                                for s in &mut ch.segments[(lo + 1)..hi] {
                                    *s = reverse_segment(*s);
                                }
                                changed = true;
                                break 'search;
                            }
                        }
                        for (ck, sk) in [(ci, si), (cj, sj)] {
                            if let Some(s) = graph
                                .chains
                                .get_mut(ck)
                                .and_then(|c| c.segments.get_mut(sk))
                            {
                                let prev = *s;
                                straighten_segment(s);
                                if *s != prev {
                                    changed = true;
                                }
                            }
                        }
                        if !changed && ci == cj && hi == lo + 1 {
                            if let Some(ch) = graph.chains.get_mut(ci) {
                                let p0_lo = ch.segments[lo].p0;
                                let p3_hi = ch.segments[hi].p3;
                                ch.segments[lo] = straight_seg(p0_lo, p3_hi);
                                ch.segments[hi] = straight_seg(p3_hi, p3_hi);
                                changed = true;
                            }
                        } else if !changed && ci != cj {
                            for (ck, sk) in [(ci, si), (cj, sj)] {
                                if let Some(ch) = graph.chains.get_mut(ck) {
                                    if sk + 1 < ch.segments.len() {
                                        let anchor = ch.segments[sk].p0;
                                        let next_end = ch.segments[sk + 1].p3;
                                        ch.segments[sk] = straight_seg(anchor, anchor);
                                        ch.segments[sk + 1] = straight_seg(anchor, next_end);
                                        changed = true;
                                        break;
                                    } else if sk > 0 {
                                        let prev_start = ch.segments[sk - 1].p0;
                                        let anchor = ch.segments[sk].p3;
                                        ch.segments[sk - 1] = straight_seg(prev_start, anchor);
                                        ch.segments[sk] = straight_seg(anchor, anchor);
                                        changed = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if changed {
                            break 'search;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
    }
}

fn collect_chain_chords(segments: &[BezierSegment]) -> Vec<(usize, Point2D<f64>, Point2D<f64>)> {
    let mut chords = Vec::with_capacity(segments.len() * 4);
    for (si, seg) in segments.iter().enumerate() {
        let pts = [
            seg.p0,
            seg.sample(0.25),
            seg.sample(0.5),
            seg.sample(0.75),
            seg.p3,
        ];
        for w in pts.windows(2) {
            if w[0].distance(w[1]) > 1.0e-9 {
                chords.push((si, w[0], w[1]));
            }
        }
    }
    chords
}

#[inline]
fn straight_seg(a: Point2D<f64>, b: Point2D<f64>) -> BezierSegment {
    BezierSegment {
        p0: a,
        p1: Point2D::new(a.x + (b.x - a.x) / 3.0, a.y + (b.y - a.y) / 3.0),
        p2: Point2D::new(a.x + 2.0 * (b.x - a.x) / 3.0, a.y + 2.0 * (b.y - a.y) / 3.0),
        p3: b,
    }
}

#[inline]
fn straighten_segment(seg: &mut BezierSegment) {
    *seg = straight_seg(seg.p0, seg.p3);
}

#[inline]
fn is_straight_seg(seg: &BezierSegment) -> bool {
    *seg == straight_seg(seg.p0, seg.p3)
}

#[inline]
pub(crate) fn segments_intersect(
    a: Point2D<f64>,
    b: Point2D<f64>,
    c: Point2D<f64>,
    d: Point2D<f64>,
) -> bool {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return false;
    }
    let o1 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let o2 = (b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x);
    let o3 = (d.x - c.x) * (a.y - c.y) - (d.y - c.y) * (a.x - c.x);
    let o4 = (d.x - c.x) * (b.y - c.y) - (d.y - c.y) * (b.x - c.x);
    (o1 * o2 < -1.0e-12) && (o3 * o4 < -1.0e-12)
}
