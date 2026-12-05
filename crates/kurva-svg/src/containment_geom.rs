//! 2D polygon flattening, bounding-box, winding, and segment-distance helpers
//! supporting topological hole containment analysis.

use kurva_types::{BezierSegment, Point2D, VectorPath};

pub(crate) type Poly = Vec<(f64, f64)>;
pub(crate) type BBox = (f64, f64, f64, f64);

pub(crate) fn flatten_path(path: &VectorPath) -> (Poly, BBox) {
    let mut poly = Vec::with_capacity(path.segments.len() * 2);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut push = |p: Point2D<f64>| {
        (min_x, min_y) = (min_x.min(p.x), min_y.min(p.y));
        (max_x, max_y) = (max_x.max(p.x), max_y.max(p.y));
        poly.push((p.x, p.y));
    };
    for seg in &path.segments {
        push(seg.p0);
        if is_curved(seg) {
            let chord = (seg.p3.x - seg.p0.x).hypot(seg.p3.y - seg.p0.y);
            let steps = (chord / 16.0).ceil().clamp(2.0, 12.0) as usize;
            for k in 1..steps {
                push(seg.sample(k as f64 / steps as f64));
            }
        }
    }
    if let Some(last) = path.segments.last() {
        let p = last.p3;
        (min_x, min_y) = (min_x.min(p.x), min_y.min(p.y));
        (max_x, max_y) = (max_x.max(p.x), max_y.max(p.y));
        if poly.first().copied() != Some((p.x, p.y)) {
            poly.push((p.x, p.y));
        }
    }
    (poly, (min_x, min_y, max_x, max_y))
}

fn is_curved(s: &BezierSegment) -> bool {
    let (dx, dy) = (s.p3.x - s.p0.x, s.p3.y - s.p0.y);
    let (e1x, e1y) = (s.p1.x - (s.p0.x + dx / 3.0), s.p1.y - (s.p0.y + dy / 3.0));
    let (e2x, e2y) = (
        s.p2.x - (s.p0.x + dx * (2.0 / 3.0)),
        s.p2.y - (s.p0.y + dy * (2.0 / 3.0)),
    );
    e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y > 1.0e-4
}

pub(crate) fn bbox_contains(outer: BBox, inner: BBox, pad: f64) -> bool {
    outer.0 - pad <= inner.0
        && outer.1 - pad <= inner.1
        && outer.2 + pad >= inner.2
        && outer.3 + pad >= inner.3
}

pub(crate) fn point_in_bbox(pt: (f64, f64), b: BBox, pad: f64) -> bool {
    pt.0 >= b.0 - pad && pt.0 <= b.2 + pad && pt.1 >= b.1 - pad && pt.1 <= b.3 + pad
}

pub(crate) fn winding_number(poly: &[(f64, f64)], pt: (f64, f64)) -> i32 {
    if poly.len() < 3 {
        return 0;
    }
    let mut wn = 0_i32;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if a.1 <= pt.1 {
            if b.1 > pt.1 && ((b.0 - a.0) * (pt.1 - a.1) - (pt.0 - a.0) * (b.1 - a.1)) > 0.0 {
                wn += 1;
            }
        } else if b.1 <= pt.1 && ((b.0 - a.0) * (pt.1 - a.1) - (pt.0 - a.0) * (b.1 - a.1)) < 0.0 {
            wn -= 1;
        }
    }
    wn
}

pub(crate) fn point_seg_dist_sq(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let abx = b.0 - a.0;
    let aby = b.1 - a.1;
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1.0e-12 {
        return (p.0 - a.0).powi(2) + (p.1 - a.1).powi(2);
    }
    let t = (((p.0 - a.0) * abx + (p.1 - a.1) * aby) / len_sq).clamp(0.0, 1.0);
    let dx = p.0 - (a.0 + t * abx);
    let dy = p.1 - (a.1 + t * aby);
    dx * dx + dy * dy
}
