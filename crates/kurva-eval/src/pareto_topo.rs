//! Watertight topology integrity metrics (`Delta beta_0`, `Delta beta_1`, `clDice`,
//! `self_intersections`, `twin_gaps`) for the 5-Dimensional Pareto Gate.

use kurva_types::{VectorGraph, VectorPath};

use crate::pareto_metrics::luma_lin;
use crate::RgbaImage;

fn fg_mask(img: &RgbaImage) -> Vec<bool> {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let bg = luma_lin(img.get_pixel(0, 0));
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            out[y * w + x] = p[3] >= 128 && (luma_lin(p) - bg).abs() > 0.08;
        }
    }
    out
}

fn betti_0_1(mask: &[bool], w: usize, h: usize) -> (isize, isize) {
    if w == 0 || h == 0 {
        return (0, 0);
    }
    let mut vis = vec![false; w * h];
    let mut stack = Vec::new();
    let (mut b0, mut b1) = (0isize, 0isize);
    for start in 0..(w * h) {
        if vis[start] {
            continue;
        }
        let is_fg = mask[start];
        vis[start] = true;
        stack.push(start);
        let mut touches_border = false;
        while let Some(idx) = stack.pop() {
            let (x, y) = (idx % w, idx / w);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            let dirs: &[(isize, isize)] = if is_fg {
                &[(-1, 0), (1, 0), (0, -1), (0, 1)]
            } else {
                &[
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ]
            };
            for &(dx, dy) in dirs {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let ni = ny as usize * w + nx as usize;
                    if !vis[ni] && mask[ni] == is_fg {
                        vis[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
        if is_fg {
            b0 += 1;
        } else if !touches_border {
            b1 += 1;
        }
    }
    (b0, b1)
}

fn skeleton_approx(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut skel = vec![false; w * h];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if !mask[i] {
                continue;
            }
            let n4 = usize::from(mask[i - 1])
                + usize::from(mask[i + 1])
                + usize::from(mask[i - w])
                + usize::from(mask[i + w]);
            if n4 > 0 && n4 < 4 {
                skel[i] = true;
            }
        }
    }
    skel
}

/// Computes `(delta_beta_0, delta_beta_1, cl_dice, self_intersections, twin_gaps)`.
pub fn compute_topology_metrics(
    reference: &RgbaImage,
    rendered: &RgbaImage,
    graph: &VectorGraph,
    paths: &[VectorPath],
) -> (isize, isize, f64, usize, usize) {
    let w = reference.width.min(rendered.width);
    let h = reference.height.min(rendered.height);
    let m_ref = fg_mask(reference);
    let m_ren = fg_mask(rendered);
    let (r0, r1) = betti_0_1(&m_ref, w, h);
    let (v0, v1) = betti_0_1(&m_ren, w, h);
    let s_ref = skeleton_approx(&m_ref, w, h);
    let s_ren = skeleton_approx(&m_ren, w, h);
    let (mut tp_hit, mut tp_tot, mut ts_hit, mut ts_tot) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..s_ref.len().min(s_ren.len()) {
        if s_ren[i] {
            tp_tot += 1;
            if m_ref[i] {
                tp_hit += 1;
            }
        }
        if s_ref[i] {
            ts_tot += 1;
            if m_ren[i] {
                ts_hit += 1;
            }
        }
    }
    let cl_dice = if tp_tot == 0 && ts_tot == 0 {
        1.0
    } else {
        let tprec = tp_hit as f64 / tp_tot.max(1) as f64;
        let tsens = ts_hit as f64 / ts_tot.max(1) as f64;
        if tprec + tsens > 0.0 {
            2.0 * tprec * tsens / (tprec + tsens)
        } else {
            0.0
        }
    };
    let self_x = crate::metrics_geom::count_self_intersections(paths);
    let mut twin_gaps = usize::from(graph.validate_watertightness().is_err());
    if twin_gaps == 0 && !graph.regions.is_empty() {
        twin_gaps = graph
            .chains
            .iter()
            .filter(|c| c.left_region.is_none() && c.right_region.is_none())
            .count();
    }
    ((v0 - r0).abs(), (v1 - r1).abs(), cl_dice, self_x, twin_gaps)
}
