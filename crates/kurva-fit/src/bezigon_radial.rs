//! 1-DOF analytical radial calibration for closed `Circle` and `Ellipse` primitives.

use kurva_types::{BezierSegment, Point2D, VectorGraph};

use crate::bezigon_junction::{init_base_cov, pair_bbox_window, region_lin};
use crate::green_cov::{narrow_band_window_loss, OklabImage};

pub(crate) fn calibrate_radial_primitives(graph: &mut VectorGraph, target: &OklabImage) {
    let mut flat = Vec::new();
    for ci in 0..graph.chains.len() {
        let ch = &graph.chains[ci];
        if ch.start_node != ch.end_node
            || ch.segments.len() != 4
            || ch.primitives.is_empty()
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
        let cx = orig_segs.iter().map(|s| s.p0.x).sum::<f64>() * 0.25;
        let cy = orig_segs.iter().map(|s| s.p0.y).sum::<f64>() * 0.25;
        let r_avg = orig_segs
            .iter()
            .map(|s| (s.p0.x - cx).hypot(s.p0.y - cy))
            .sum::<f64>()
            * 0.25;
        if !r_avg.is_finite() || r_avg < 2.0 {
            continue;
        }
        let eval_dr = |dr: f64, flat: &mut Vec<(Point2D<f64>, Point2D<f64>)>| -> f64 {
            let scale = (r_avg + dr) / r_avg;
            let mut total = 0.0;
            for &s in &orig_segs {
                let ns = scale_seg(s, cx, cy, scale);
                if let Some((x0, y0, ww, wh)) = pair_bbox_window(s, ns, target) {
                    if ww.saturating_mul(wh) <= 2048 {
                        let base = init_base_cov(&[s], x0, y0, ww, wh, flat);
                        total += narrow_band_window_loss(
                            &[s],
                            &[ns],
                            ll,
                            rl,
                            &base,
                            x0,
                            y0,
                            ww,
                            wh,
                            target,
                        );
                    }
                }
            }
            total
        };
        let cur_loss = eval_dr(0.0, &mut flat);
        let mut best_dr = 0.0;
        let mut best_loss = cur_loss;
        for step in [-0.30, -0.20, -0.10, 0.10, 0.20, 0.30] {
            let loss = eval_dr(step, &mut flat);
            if loss.is_finite() && loss < best_loss - 1.0e-4 {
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
        for y in 0..h {
            for x in 0..w {
                if ((x as f64 + 0.5 - 16.0).powi(2) + (y as f64 + 0.5 - 16.0).powi(2)) <= 100.0 {
                    indices[y * w + x] = 1;
                }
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
        };
        let (opt, rep) = crate::fit_and_optimize_graph(&graph, &raster, None, 0.25).expect("opt");
        assert_eq!(opt.chains[0].segments.len(), 4);
        let r_after =
            (opt.chains[0].segments[0].p0.x - 16.0).hypot(opt.chains[0].segments[0].p0.y - 16.0);
        assert!(r_after >= 9.75 && rep.vis_rmse.is_finite());
    }
}
