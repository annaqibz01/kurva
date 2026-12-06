//! Boundary contact and interior coverage probes for topological hole suppression.

use crate::containment::{LayerGeom, PathGeom};
use crate::containment_geom::{bbox_contains, point_in_bbox, point_seg_dist_sq, winding_number};

pub(crate) fn hole_interior_probes(
    hole: &PathGeom<'_>,
    children: &[&LayerGeom<'_>],
) -> Vec<(f64, f64)> {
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
    collect_edge_and_grid_probes(hole, (cx, cy), &mut probes);
    collect_child_hole_probes(hole, children, &mut probes);
    probes
}

fn collect_edge_and_grid_probes(
    hole: &PathGeom<'_>,
    centroid: (f64, f64),
    probes: &mut Vec<(f64, f64)>,
) {
    let n = hole.poly.len();
    let (cx, cy) = centroid;
    let sample_steps = n.min(16);
    for k in 0..sample_steps {
        let idx = (k * n) / sample_steps;
        let a = hole.poly[idx];
        let b = hole.poly[(idx + 1) % n];
        let (mx, my) = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        let (vx, vy) = (cx - mx, cy - my);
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
                let pt = (min_x + w * (gx as f64 / GRID as f64), py);
                if winding_number(&hole.poly, pt) != 0 {
                    probes.push(pt);
                }
            }
        }
    }
}

fn collect_child_hole_probes(
    hole: &PathGeom<'_>,
    children: &[&LayerGeom<'_>],
    probes: &mut Vec<(f64, f64)>,
) {
    let (min_x, min_y, max_x, max_y) = hole.bbox;
    // Probe inside child holes overlapping this hole to catch exposed cutouts.
    for child in children {
        let disjoint = child.bbox.2 < min_x
            || child.bbox.0 > max_x
            || child.bbox.3 < min_y
            || child.bbox.1 > max_y;
        if !bbox_contains(hole.bbox, child.bbox, 1.5) && disjoint {
            continue;
        }
        for cpg in &child.paths {
            let eligible = cpg.path.is_closed
                && cpg.signed_area < 0
                && cpg.poly.len() >= 3
                && cpg.bbox.2 >= min_x
                && cpg.bbox.0 <= max_x
                && cpg.bbox.3 >= min_y
                && cpg.bbox.1 <= max_y;
            if !eligible {
                continue;
            }
            push_single_child_hole_probes(hole, cpg, probes);
        }
    }
}

fn push_single_child_hole_probes(
    hole: &PathGeom<'_>,
    cpg: &PathGeom<'_>,
    probes: &mut Vec<(f64, f64)>,
) {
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
    let (p0, p1) = (cpg.poly[0], cpg.poly[1]);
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

pub(crate) fn hole_boundaries_touched_by_children(
    hole: &PathGeom<'_>,
    children: &[&LayerGeom<'_>],
) -> bool {
    let n = hole.poly.len();
    if n < 3 {
        return false;
    }
    let tol_sq = 1.5;
    for idx in 0..n {
        let a = hole.poly[idx];
        let b = hole.poly[(idx + 1) % n];
        let m = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        if min_dist_sq_to_children(m, children, tol_sq) > tol_sq {
            return false;
        }
    }
    true
}

fn min_dist_sq_to_children(pt: (f64, f64), children: &[&LayerGeom<'_>], stop_tol_sq: f64) -> f64 {
    let mut best_sq = f64::INFINITY;
    for child in children {
        if !point_in_bbox(pt, child.bbox, 1.5) {
            continue;
        }
        for pg in &child.paths {
            if !point_in_bbox(pt, pg.bbox, 1.5) || pg.poly.len() < 2 {
                continue;
            }
            for w in pg.poly.windows(2) {
                best_sq = best_sq.min(point_seg_dist_sq(pt, w[0], w[1]));
                if best_sq <= stop_tol_sq {
                    return best_sq;
                }
            }
            if let (Some(&first), Some(&last)) = (pg.poly.first(), pg.poly.last()) {
                best_sq = best_sq.min(point_seg_dist_sq(pt, last, first));
                if best_sq <= stop_tol_sq {
                    return best_sq;
                }
            }
        }
    }
    best_sq
}
