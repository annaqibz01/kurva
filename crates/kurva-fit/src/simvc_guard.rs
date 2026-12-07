//! Anti-self-intersection barrier guards, handle straightening, and 2-opt uncrossing.

use kurva_types::{BezierSegment, GraphChain, Point2D, VectorGraph};

use crate::curve::reverse_segment;
use crate::simvc::clamp_handle_ratio;

/// Check if two segments self-intersect (either individually or against each other).
pub(crate) fn pair_self_intersects(a: &BezierSegment, b: &BezierSegment) -> bool {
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

/// Remove intra-chain self-intersections via handle clamping, straightening, and 2-opt uncrossing.
pub(crate) fn sanitize_chain_self_intersections(chain: &mut GraphChain) {
    if !chain.primitives.is_empty() || chain.segments.is_empty() {
        return;
    }
    for seg in &mut chain.segments {
        clamp_handle_ratio(seg);
    }
    for pass in 0..3 {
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
            straighten_segment(&mut chain.segments[si]);
            straighten_segment(&mut chain.segments[sj]);
        } else if si + 1 < sj {
            let (p0_i, p3_i) = (chain.segments[si].p0, chain.segments[si].p3);
            let (p0_j, p3_j) = (chain.segments[sj].p0, chain.segments[sj].p3);
            chain.segments[si] = straight_seg(p0_i, p0_j);
            chain.segments[sj] = straight_seg(p3_i, p3_j);
            chain.segments[(si + 1)..sj].reverse();
            for s in &mut chain.segments[(si + 1)..sj] {
                *s = reverse_segment(*s);
            }
        }
    }
}

/// Remove any remaining self-intersections across closed region outer/hole cycles.
pub(crate) fn sanitize_graph_self_intersections(graph: &mut VectorGraph) {
    for r_idx in 0..graph.regions.len() {
        let mut cycles = vec![graph.regions[r_idx].outer.clone()];
        cycles.extend(graph.regions[r_idx].holes.iter().cloned());
        for cycle in cycles {
            for _ in 0..2 {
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
                for i in 0..n {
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
                        for (ci, si) in [(chords[i].0, chords[i].1), (chords[j].0, chords[j].1)] {
                            if let Some(s) = graph
                                .chains
                                .get_mut(ci)
                                .and_then(|c| c.segments.get_mut(si))
                            {
                                straighten_segment(s);
                                changed = true;
                            }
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
