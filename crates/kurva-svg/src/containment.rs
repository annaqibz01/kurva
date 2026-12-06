//! Topological containment ordering and Parent-Containment Hole Suppression.
//!
//! Eliminates anti-aliased conflation seams between enclosing parent fills and
//! enclosed opaque children without altering stroke widths on typography.

use crate::containment_geom::{
    bbox_contains, flatten_path, point_in_bbox, point_seg_dist_sq, winding_number, BBox, Poly,
};
use crate::lattice::Lattice;
use crate::underlay::{signed_double_area, Layer};
use kurva_types::VectorPath;

#[derive(Clone)]
struct PathGeom<'a> {
    path: &'a VectorPath,
    signed_area: i128,
    poly: Poly,
    bbox: BBox,
}

struct LayerGeom<'a> {
    color_id: u8,
    double_area: i128,
    max_shell_area: i128,
    paths: Vec<PathGeom<'a>>,
    bbox: BBox,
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

fn hole_interior_probes(hole: &PathGeom<'_>, children: &[&LayerGeom<'_>]) -> Vec<(f64, f64)> {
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

    let mut probes = Vec::with_capacity(64);
    if winding_number(&hole.poly, (cx, cy)) != 0 {
        probes.push((cx, cy));
    }
    let sample_steps = n.min(16);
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

    // Dense interior grid inside the hole bbox to catch large eccentric pockets.
    let (min_x, min_y, max_x, max_y) = hole.bbox;
    let (w, h) = (max_x - min_x, max_y - min_y);
    if w > 1.0 && h > 1.0 {
        const GRID: usize = 8;
        for gy in 1..GRID {
            let py = min_y + h * (gy as f64 / GRID as f64);
            for gx in 1..GRID {
                let px = min_x + w * (gx as f64 / GRID as f64);
                let pt = (px, py);
                if winding_number(&hole.poly, pt) != 0 {
                    probes.push(pt);
                }
            }
        }
    }

    // Also probe inside any holes belonging to child layers overlapping this hole
    // (catches nested cutouts that expose background/earlier layers through children).
    for child in children {
        if !bbox_contains(hole.bbox, child.bbox, 1.5)
            && (child.bbox.2 < min_x
                || child.bbox.0 > max_x
                || child.bbox.3 < min_y
                || child.bbox.1 > max_y)
        {
            continue;
        }
        for cpg in &child.paths {
            if cpg.path.is_closed
                && cpg.signed_area < 0
                && cpg.poly.len() >= 3
                && cpg.bbox.2 >= min_x
                && cpg.bbox.0 <= max_x
                && cpg.bbox.3 >= min_y
                && cpg.bbox.1 <= max_y
            {
                let cn = cpg.poly.len();
                let (mut hx, mut hy) = (0.0, 0.0);
                for &(x, y) in &cpg.poly {
                    hx += x;
                    hy += y;
                }
                let hc = (hx / cn as f64, hy / cn as f64);
                if point_in_bbox(hc, hole.bbox, 0.0)
                    && winding_number(&cpg.poly, hc) != 0
                    && winding_number(&hole.poly, hc) != 0
                {
                    probes.push(hc);
                }
                let p0 = cpg.poly[0];
                let p1 = cpg.poly[1];
                let mid = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
                let dir = (hc.0 - mid.0, hc.1 - mid.1);
                let dlen = dir.0.hypot(dir.1);
                if dlen > 0.25 {
                    let inset = (dlen * 0.2).clamp(0.25, 1.0);
                    let pt = (
                        mid.0 + dir.0 * (inset / dlen),
                        mid.1 + dir.1 * (inset / dlen),
                    );
                    if point_in_bbox(pt, hole.bbox, 0.0)
                        && winding_number(&cpg.poly, pt) != 0
                        && winding_number(&hole.poly, pt) != 0
                    {
                        probes.push(pt);
                    }
                }
            }
        }
    }

    probes
}

fn hole_boundaries_touched_by_children(hole: &PathGeom<'_>, children: &[&LayerGeom<'_>]) -> bool {
    let n = hole.poly.len();
    if n < 3 {
        return false;
    }
    let tol_sq = 1.5;
    for idx in 0..n {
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
                if best_sq > tol_sq {
                    if let (Some(&first), Some(&last)) = (pg.poly.first(), pg.poly.last()) {
                        best_sq = best_sq.min(point_seg_dist_sq(m, last, first));
                    }
                }
                if best_sq <= tol_sq {
                    break;
                }
            }
            if best_sq <= tol_sq {
                break;
            }
        }
        if best_sq > tol_sq {
            return false;
        }
    }
    true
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
                    && !cp.poly.is_empty()
                    && geoms[p].paths.iter().any(|hp| {
                        if !(hp.path.is_closed
                            && hp.signed_area < 0
                            && bbox_contains(hp.bbox, cp.bbox, 1.5))
                        {
                            return false;
                        }
                        let step = (cp.poly.len() / 8).max(1);
                        cp.poly
                            .iter()
                            .step_by(step)
                            .all(|&pt| winding_number(&hp.poly, pt) != 0)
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

fn build_layer_geoms<'a>(layers: Vec<Layer<'a>>, lattice: Lattice) -> Vec<LayerGeom<'a>> {
    layers
        .into_iter()
        .map(|layer| {
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut max_shell_area = 0_i128;
            let paths = layer
                .paths
                .into_iter()
                .map(|path| {
                    let signed_area = signed_double_area(path, lattice);
                    max_shell_area = max_shell_area.max(signed_area);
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
        .collect()
}

fn should_suppress_hole(pg: &PathGeom<'_>, children: &[&LayerGeom<'_>]) -> bool {
    if !pg.path.is_closed || pg.signed_area >= 0 || children.is_empty() {
        return false;
    }
    if !hole_boundaries_touched_by_children(pg, children) {
        return false;
    }
    let probes = hole_interior_probes(pg, children);
    !probes.is_empty()
        && probes
            .iter()
            .all(|&pt| children.iter().any(|child| layer_fills_point(child, pt)))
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

    let geoms = reorder_parent_before_enclosed_children(build_layer_geoms(layers, lattice));
    let n_layers = geoms.len();
    let mut result = Vec::with_capacity(n_layers);

    for i in 0..n_layers {
        let children: Vec<&LayerGeom<'_>> = geoms[i + 1..].iter().collect();
        let kept_paths = geoms[i]
            .paths
            .iter()
            .filter(|pg| !should_suppress_hole(pg, &children))
            .map(|pg| pg.path)
            .collect();
        result.push(Layer::from_parts(
            geoms[i].color_id,
            kept_paths,
            geoms[i].double_area,
        ));
    }
    result
}
