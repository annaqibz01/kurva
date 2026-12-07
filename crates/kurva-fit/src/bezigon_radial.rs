//! 1-DOF analytical radial calibration for closed `Circle` and `Ellipse` primitives.

use kurva_types::{BezierSegment, Point2D, VectorGraph};

use crate::bezigon_junction::region_lin;
use crate::green_cov::{linear_rgb_to_oklab, OklabImage};

const PERIM_SAMPLES_PER_SEG: usize = 16;

pub(crate) fn calibrate_radial_primitives(graph: &mut VectorGraph, target: &OklabImage) {
    if target.width == 0 || target.height == 0 {
        return;
    }
    for ci in 0..graph.chains.len() {
        let ch = &graph.chains[ci];
        let is_circle = crate::raster_probe::fits_algebraic_circle(&ch.segments).is_some();
        if ch.start_node != ch.end_node
            || !(4..=8).contains(&ch.segments.len())
            || (ch.primitives.is_empty() && !is_circle)
            || graph.nodes[ch.start_node].valence != 2
            || graph.nodes[ch.start_node].pinned
        {
            continue;
        }
        let (Some(ll), Some(rl)) = (
            region_lin(graph, ch.left_region),
            region_lin(graph, ch.right_region),
        ) else {
            continue;
        };
        let orig_segs = ch.segments.clone();
        let inv_n = 1.0 / orig_segs.len() as f64;
        let cx = orig_segs.iter().map(|s| s.p0.x).sum::<f64>() * inv_n;
        let cy = orig_segs.iter().map(|s| s.p0.y).sum::<f64>() * inv_n;
        let r_avg = orig_segs
            .iter()
            .map(|s| (s.p0.x - cx).hypot(s.p0.y - cy))
            .sum::<f64>()
            * inv_n;
        if !r_avg.is_finite() || r_avg < 1.5 {
            continue;
        }

        // Collect perimeter boundary pixels (at p and p + 0.5*u) and outward normals.
        let mut probes = Vec::with_capacity(8 * PERIM_SAMPLES_PER_SEG);
        for &s in &orig_segs {
            for k in 0..PERIM_SAMPLES_PER_SEG {
                let t = (k as f64 + 0.5) / PERIM_SAMPLES_PER_SEG as f64;
                let p = s.sample(t);
                let (nx, ny) = (p.x - cx, p.y - cy);
                let n_len = nx.hypot(ny);
                if n_len <= 1.0e-9 {
                    continue;
                }
                let (ux, uy) = (nx / n_len, ny / n_len);
                let ix0 = (p.x.floor() as isize).clamp(0, target.width as isize - 1) as usize;
                let iy0 = (p.y.floor() as isize).clamp(0, target.height as isize - 1) as usize;
                probes.push((p, ux, uy, ix0, iy0));
                for off in [-0.6_f64, 0.6_f64] {
                    let ix1 = ((p.x + off * ux).floor() as isize)
                        .clamp(0, target.width as isize - 1) as usize;
                    let iy1 = ((p.y + off * uy).floor() as isize)
                        .clamp(0, target.height as isize - 1)
                        as usize;
                    if !probes
                        .iter()
                        .any(|&(_, _, _, px, py)| (px, py) == (ix1, iy1))
                    {
                        probes.push((p, ux, uy, ix1, iy1));
                    }
                }
            }
        }
        if probes.is_empty() {
            continue;
        }

        let (p_ref, u_ref_x, u_ref_y, _, _) = probes[0];
        let in_ix = ((p_ref.x - 2.0 * u_ref_x).floor() as isize).clamp(0, target.width as isize - 1)
            as usize;
        let in_iy = ((p_ref.y - 2.0 * u_ref_y).floor() as isize)
            .clamp(0, target.height as isize - 1) as usize;
        let in_sample_lab = target.target_lab[in_iy * target.width + in_ix];
        let l_lab = linear_rgb_to_oklab(ll);
        let r_lab = linear_rgb_to_oklab(rl);
        let dl = (l_lab[0] - in_sample_lab[0]).powi(2)
            + (l_lab[1] - in_sample_lab[1]).powi(2)
            + (l_lab[2] - in_sample_lab[2]).powi(2);
        let dr_c = (r_lab[0] - in_sample_lab[0]).powi(2)
            + (r_lab[1] - in_sample_lab[1]).powi(2)
            + (r_lab[2] - in_sample_lab[2]).powi(2);
        let (in_lin, out_lin) = if dl <= dr_c { (ll, rl) } else { (rl, ll) };

        let eval_dr = |dr: f64| -> f64 {
            let mut loss = 0.0;
            for &(p, ux, uy, ix, iy) in &probes {
                let qx = p.x + dr * ux;
                let qy = p.y + dr * uy;
                let px_c = ix as f64 + 0.5;
                let py_c = iy as f64 + 0.5;
                // Signed distance inside the primitive (positive inside).
                let sd = (qx - px_c) * ux + (qy - py_c) * uy;
                let cov_in = (0.5 + sd).clamp(0.0, 1.0);
                let cov_out = 1.0 - cov_in;
                let pred = linear_rgb_to_oklab([
                    cov_in * in_lin[0] + cov_out * out_lin[0],
                    cov_in * in_lin[1] + cov_out * out_lin[1],
                    cov_in * in_lin[2] + cov_out * out_lin[2],
                ]);
                let tgt = target.target_lab[iy * target.width + ix];
                let d = (pred[0] - tgt[0]).powi(2)
                    + (pred[1] - tgt[1]).powi(2)
                    + (pred[2] - tgt[2]).powi(2);
                if d.is_finite() {
                    loss += d;
                }
            }
            loss
        };

        let cur_loss = eval_dr(0.0);
        let mut best_dr = 0.0;
        let mut best_loss = cur_loss;
        for step in [
            -0.40, -0.30, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.30, 0.40,
        ] {
            let loss = eval_dr(step);
            if loss.is_finite() && loss < best_loss - 1.0e-5 {
                best_loss = loss;
                best_dr = step;
            }
        }
        if best_dr != 0.0 {
            let scale = (r_avg + best_dr) / r_avg;
            for s in &mut graph.chains[ci].segments {
                *s = scale_seg(*s, cx, cy, scale);
            }
            let p0 = graph.chains[ci].segments[0].p0;
            let nid = graph.chains[ci].start_node;
            graph.nodes[nid].pos = p0;
            if let Some(first) = graph.chains[ci].samples.first_mut() {
                *first = p0;
            }
            if let Some(last) = graph.chains[ci].samples.last_mut() {
                *last = p0;
            }
        }
    }
}

fn scale_seg(s: BezierSegment, cx: f64, cy: f64, scale: f64) -> BezierSegment {
    let sc = |p: Point2D<f64>| Point2D::new(cx + (p.x - cx) * scale, cy + (p.y - cy) * scale);
    BezierSegment {
        p0: sc(s.p0),
        p1: sc(s.p1),
        p2: sc(s.p2),
        p3: sc(s.p3),
    }
}

#[cfg(test)]
mod tests {
    use kurva_types::{
        ColorRgb, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, IndexedRaster,
        Point2D, VectorGraph,
    };

    #[test]
    fn radial_calibration_recovers_shrunk_circle_radius() {
        let (c0, c1) = (ColorRgb::new(20, 20, 20), ColorRgb::new(230, 230, 230));
        let (w, h) = (32usize, 32usize);
        let mut indices = vec![0u8; w * h];
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let d = (x as f64 + 0.5 - 16.0).hypot(y as f64 + 0.5 - 16.0) - 10.0;
                if d <= 0.0 {
                    indices[y * w + x] = 1;
                }
                let cov = (0.5 - d).clamp(0.0, 1.0);
                let off = (y * w + x) * 4;
                let v = (20.0 * (1.0 - cov) + 230.0 * cov).round() as u8;
                rgba[off..off + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let raster = IndexedRaster {
            width: w,
            height: h,
            palette: vec![c0, c1],
            indices,
        };
        let samples: Vec<Point2D<f64>> = (0..=48)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * (i % 48) as f64 / 48.0;
                Point2D::new(16.0 + 9.75 * a.cos(), 16.0 + 9.75 * a.sin())
            })
            .collect();
        let graph = VectorGraph {
            width: w,
            height: h,
            palette: vec![c0, c1],
            nodes: vec![GraphNode {
                id: 0,
                pos: samples[0],
                valence: 2,
                ..Default::default()
            }],
            chains: vec![GraphChain {
                id: 0,
                start_node: 0,
                end_node: 0,
                samples,
                left_region: Some(1),
                right_region: Some(0),
                ..Default::default()
            }],
            regions: vec![
                GraphRegion {
                    id: 0,
                    color: c0,
                    fill: FillStyle::Solid(c0),
                    signed_area: 1024.0,
                    ..Default::default()
                },
                GraphRegion {
                    id: 1,
                    color: c1,
                    fill: FillStyle::Solid(c1),
                    outer: vec![DirectedChainRef {
                        chain_id: 0,
                        reversed: false,
                    }],
                    signed_area: 298.6,
                    ..Default::default()
                },
            ],
            ..VectorGraph::default()
        };
        let (opt, rep) =
            crate::fit_and_optimize_graph(&graph, &raster, Some(&rgba), 0.25).expect("opt");
        assert_eq!(opt.chains[0].segments.len(), 4);
        let r_after =
            (opt.chains[0].segments[0].p0.x - 16.0).hypot(opt.chains[0].segments[0].p0.y - 16.0);
        assert!(r_after >= 9.8, "expected r_after >= 9.8, got {r_after}");
        assert!(rep.vis_rmse.is_finite());
    }
}
