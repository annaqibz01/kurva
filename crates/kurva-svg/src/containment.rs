//! Topological containment ordering and Parent-Containment Hole Suppression.
//!
//! Eliminates anti-aliased conflation seams between enclosing parent fills and
//! enclosed opaque children without altering stroke widths on typography.

use crate::lattice::Lattice;
use crate::underlay::{signed_double_area, Layer};
use kurva_types::{BezierSegment, Point2D, VectorPath};

#[derive(Clone)]
struct PathGeom<'a> {
    path: &'a VectorPath,
    signed_area: i128,
    poly: Vec<(f64, f64)>,
    bbox: (f64, f64, f64, f64),
}

struct LayerGeom<'a> {
    color_id: u8,
    double_area: i128,
    max_shell_area: i128,
    paths: Vec<PathGeom<'a>>,
    bbox: (f64, f64, f64, f64),
}

type Poly = Vec<(f64, f64)>;
type BBox = (f64, f64, f64, f64);

fn flatten_path(path: &VectorPath) -> (Poly, BBox) {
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

fn bbox_contains(outer: BBox, inner: BBox, pad: f64) -> bool {
    outer.0 - pad <= inner.0
        && outer.1 - pad <= inner.1
        && outer.2 + pad >= inner.2
        && outer.3 + pad >= inner.3
}

fn point_in_bbox(pt: (f64, f64), b: BBox, pad: f64) -> bool {
    pt.0 >= b.0 - pad && pt.0 <= b.2 + pad && pt.1 >= b.1 - pad && pt.1 <= b.3 + pad
}

fn winding_number(poly: &[(f64, f64)], pt: (f64, f64)) -> i32 {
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

fn layer_fills_point(layer: &LayerGeom<'_>, pt: (f64, f64)) -> bool {
    point_in_bbox(pt, layer.bbox, 0.0)
        && layer
            .paths
            .iter()
            .filter(|pg| pg.path.is_closed && point_in_bbox(pt, pg.bbox, 0.0))
            .map(|pg| winding_number(&pg.poly, pt))
            .sum::<i32>()
            != 0
}

fn hole_interior_probes(hole: &PathGeom<'_>) -> Vec<(f64, f64)> {
    let n = hole.poly.len();
    if n < 3 {
        return Vec::new();
    }
    let (mut cx, mut cy) = (0.0, 0.0);
    for &(x, y) in &hole.poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;

    let mut probes = Vec::with_capacity(17);
    if winding_number(&hole.poly, (cx, cy)) != 0 {
        probes.push((cx, cy));
    }
    let sample_steps = n.min(8);
    for k in 0..sample_steps {
        let idx = (k * n) / sample_steps;
        let a = hole.poly[idx];
        let b = hole.poly[(idx + 1) % n];
        let mx = 0.5 * (a.0 + b.0);
        let my = 0.5 * (a.1 + b.1);
        let vx = cx - mx;
        let vy = cy - my;
        let len = vx.hypot(vy);
        if len > 0.25 {
            let inset = (len * 0.15).clamp(0.25, 1.5);
            let p_near = (mx + vx * (inset / len), my + vy * (inset / len));
            if winding_number(&hole.poly, p_near) != 0 {
                probes.push(p_near);
            }
        }
        let p_mid = (0.5 * (mx + cx), 0.5 * (my + cy));
        if winding_number(&hole.poly, p_mid) != 0 {
            probes.push(p_mid);
        }
    }
    probes
}

fn hole_boundaries_touched_by_children(hole: &PathGeom<'_>, children: &[&LayerGeom<'_>]) -> bool {
    let n = hole.poly.len();
    if n < 3 {
        return false;
    }
    let checks = n.min(8);
    let tol_sq = 2.25;
    for k in 0..checks {
        let idx = (k * n) / checks;
        let a = hole.poly[idx];
        let b = hole.poly[(idx + 1) % n];
        let m = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        let mut best_sq = f64::INFINITY;
        for child in children {
            if !point_in_bbox(m, child.bbox, 1.5) {
                continue;
            }
            for pg in &child.paths {
                if !point_in_bbox(m, pg.bbox, 1.5) || pg.poly.len() < 2 {
                    continue;
                }
                for w in pg.poly.windows(2) {
                    best_sq = best_sq.min(point_seg_dist_sq(m, w[0], w[1]));
                    if best_sq <= tol_sq {
                        break;
                    }
                }
                if let (Some(&first), Some(&last)) = (pg.poly.first(), pg.poly.last()) {
                    best_sq = best_sq.min(point_seg_dist_sq(m, last, first));
                }
            }
        }
        if best_sq > tol_sq {
            return false;
        }
    }
    true
}

fn point_seg_dist_sq(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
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

fn reorder_parent_before_enclosed_children<'a>(
    mut geoms: Vec<LayerGeom<'a>>,
) -> Vec<LayerGeom<'a>> {
    let count = geoms.len();
    if count < 2 {
        return geoms;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); count];
    let mut indeg = vec![0_usize; count];

    for p in 0..count {
        for c in 0..count {
            if p == c || geoms[p].max_shell_area <= geoms[c].max_shell_area {
                continue;
            }
            // Only swap p before c when every path of c fits strictly inside one hole of p.
            let enclosed = geoms[c].paths.iter().all(|cp| {
                cp.signed_area > 0
                    && geoms[p].paths.iter().any(|hp| {
                        hp.path.is_closed
                            && hp.signed_area < 0
                            && bbox_contains(hp.bbox, cp.bbox, 1.5)
                            && cp
                                .poly
                                .first()
                                .is_some_and(|&pt| winding_number(&hp.poly, pt) != 0)
                    })
            });
            if enclosed {
                adj[p].push(c);
                indeg[c] += 1;
            }
        }
    }

    let mut placed = vec![false; count];
    let mut order = Vec::with_capacity(count);
    for _ in 0..count {
        let Some(next) = (0..count).find(|&i| !placed[i] && indeg[i] == 0) else {
            return geoms;
        };
        placed[next] = true;
        order.push(next);
        for &child in &adj[next] {
            indeg[child] -= 1;
        }
    }

    let mut slots: Vec<Option<LayerGeom<'a>>> = geoms.drain(..).map(Some).collect();
    order
        .into_iter()
        .filter_map(|idx| slots[idx].take())
        .collect()
}

/// Reorders parent layers before strictly enclosed child layers and drops holes
/// that are 100% filled by layers emitted afterward.
pub(crate) fn suppress_enclosed_holes<'a>(
    layers: Vec<Layer<'a>>,
    lattice: Lattice,
) -> Vec<Layer<'a>> {
    if layers.len() < 2 {
        return layers;
    }
    let has_any_holes = layers.iter().any(|layer| {
        layer
            .paths
            .iter()
            .any(|p| p.is_closed && signed_double_area(p, lattice) < 0)
    });
    if !has_any_holes {
        return layers;
    }

    let geoms: Vec<LayerGeom<'a>> = layers
        .into_iter()
        .map(|layer| {
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut max_shell_area = 0_i128;
            let paths: Vec<PathGeom<'a>> = layer
                .paths
                .into_iter()
                .map(|path| {
                    let signed_area = signed_double_area(path, lattice);
                    if signed_area > max_shell_area {
                        max_shell_area = signed_area;
                    }
                    let (poly, bbox) = flatten_path(path);
                    min_x = min_x.min(bbox.0);
                    min_y = min_y.min(bbox.1);
                    max_x = max_x.max(bbox.2);
                    max_y = max_y.max(bbox.3);
                    PathGeom {
                        path,
                        signed_area,
                        poly,
                        bbox,
                    }
                })
                .collect();
            LayerGeom {
                color_id: layer.color_id,
                double_area: layer.double_area,
                max_shell_area,
                paths,
                bbox: (min_x, min_y, max_x, max_y),
            }
        })
        .collect();

    let geoms = reorder_parent_before_enclosed_children(geoms);
    let n_layers = geoms.len();
    let mut result = Vec::with_capacity(n_layers);

    for i in 0..n_layers {
        let children: Vec<&LayerGeom<'_>> = geoms[i + 1..].iter().collect();
        let mut kept_paths = Vec::with_capacity(geoms[i].paths.len());
        for pg in &geoms[i].paths {
            let suppress = pg.path.is_closed && pg.signed_area < 0 && !children.is_empty() && {
                let probes = hole_interior_probes(pg);
                !probes.is_empty()
                    && probes
                        .iter()
                        .all(|&pt| children.iter().any(|child| layer_fills_point(child, pt)))
                    && hole_boundaries_touched_by_children(pg, &children)
            };
            if !suppress {
                kept_paths.push(pg.path);
            }
        }
        result.push(Layer::from_parts(
            geoms[i].color_id,
            kept_paths,
            geoms[i].double_area,
        ));
    }
    result
}
