//! Linear-light anti-aliased rasterizer for open stroke chains (`stroke_width.is_some()`).

use crate::green_area::{subdivide_cubic, LineSeg, DEFAULT_FLATNESS_TOL};
use crate::rasterizer::{linear_to_srgb, srgb_to_linear};
use crate::RgbaImage;
use kurva_types::{ColorRgb, Point2D, VectorGraph};

fn resolve_chain_ink(graph: &VectorGraph, chain: &kurva_types::GraphChain) -> ColorRgb {
    let from_region = |rid: Option<usize>| -> Option<ColorRgb> {
        let r = graph.regions.get(rid?)?;
        if Some(r.color) == graph.bg_color {
            None
        } else {
            Some(r.color)
        }
    };
    from_region(chain.left_region)
        .or_else(|| from_region(chain.right_region))
        .or_else(|| {
            chain
                .left_region
                .and_then(|id| graph.regions.get(id))
                .map(|r| r.color)
        })
        .or_else(|| {
            chain
                .right_region
                .and_then(|id| graph.regions.get(id))
                .map(|r| r.color)
        })
        .or_else(|| {
            graph
                .palette
                .iter()
                .rev()
                .find(|&&c| Some(c) != graph.bg_color)
                .copied()
        })
        .or_else(|| graph.palette.last().copied())
        .unwrap_or(ColorRgb::new(28, 30, 34))
}

pub(crate) fn rasterize_stroke_graph(
    graph: &VectorGraph,
    width: usize,
    height: usize,
) -> RgbaImage {
    let total = width * height;
    let bg = graph.bg_color.unwrap_or(ColorRgb::new(255, 255, 255));
    let bg_lin = [
        srgb_to_linear(bg.r),
        srgb_to_linear(bg.g),
        srgb_to_linear(bg.b),
    ];

    let mut colors: Vec<ColorRgb> = Vec::new();
    let mut chain_colors: Vec<(usize, ColorRgb)> = Vec::new();
    for (idx, chain) in graph.chains.iter().enumerate() {
        if chain.stroke_width.is_none() {
            continue;
        }
        let ink = resolve_chain_ink(graph, chain);
        if !colors.contains(&ink) {
            colors.push(ink);
        }
        chain_colors.push((idx, ink));
    }

    let mut lin_buf = vec![bg_lin; total];
    let mut cov_buf = vec![0.0_f64; total];

    for ink in colors {
        cov_buf.fill(0.0);
        for &(idx, c) in &chain_colors {
            if c != ink {
                continue;
            }
            let chain = &graph.chains[idx];
            let Some(sw) = chain.stroke_width else {
                continue;
            };
            let half_w = (sw * 0.5).max(0.5);
            for (a, b) in flatten_chain_segs(chain) {
                splat_capsule(&mut cov_buf, width, height, a, b, half_w);
            }
        }
        let ink_lin = [
            srgb_to_linear(ink.r),
            srgb_to_linear(ink.g),
            srgb_to_linear(ink.b),
        ];
        for (px, &a) in lin_buf.iter_mut().zip(cov_buf.iter()) {
            let t = a.clamp(0.0, 1.0);
            if t > 0.0 {
                px[0] = px[0] * (1.0 - t) + ink_lin[0] * t;
                px[1] = px[1] * (1.0 - t) + ink_lin[1] * t;
                px[2] = px[2] * (1.0 - t) + ink_lin[2] * t;
            }
        }
    }

    let mut data = Vec::with_capacity(total * 4);
    for px in lin_buf {
        data.push(linear_to_srgb(px[0]));
        data.push(linear_to_srgb(px[1]));
        data.push(linear_to_srgb(px[2]));
        data.push(255);
    }
    RgbaImage {
        width,
        height,
        data,
    }
}

fn flatten_chain_segs(chain: &kurva_types::GraphChain) -> Vec<LineSeg> {
    if chain.segments.is_empty() {
        return chain.samples.windows(2).map(|w| (w[0], w[1])).collect();
    }
    let mut segs = Vec::with_capacity(chain.segments.len() * 8);
    for seg in &chain.segments {
        if subdivide_cubic(seg, DEFAULT_FLATNESS_TOL, 0, &mut segs).is_err() {
            segs.push((seg.p0, seg.p3));
        }
    }
    segs
}

fn splat_capsule(
    cov: &mut [f64],
    w: usize,
    h: usize,
    a: Point2D<f64>,
    b: Point2D<f64>,
    half_w: f64,
) {
    let pad = half_w + 1.0;
    let x0 = ((a.x.min(b.x) - pad).floor().max(0.0) as usize).min(w);
    let y0 = ((a.y.min(b.y) - pad).floor().max(0.0) as usize).min(h);
    let x1 = ((a.x.max(b.x) + pad).ceil().max(0.0) as usize).min(w);
    let y1 = ((a.y.max(b.y) + pad).ceil().max(0.0) as usize).min(h);

    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;

    for py in y0..y1 {
        let cy = py as f64 + 0.5;
        for px in x0..x1 {
            let cx = px as f64 + 0.5;
            let t = if len_sq > 1.0e-12 {
                (((cx - a.x) * dx + (cy - a.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let qx = a.x + t * dx;
            let qy = a.y + t * dy;
            let d = ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt();
            let alpha = (half_w + 0.5 - d).clamp(0.0, 1.0);
            let slot = py * w + px;
            if alpha > cov[slot] {
                cov[slot] = alpha;
            }
        }
    }
}
