//! Linear-light anti-aliased rasterizer for open stroke chains (`stroke_width.is_some()`).

use crate::rasterizer::{linear_to_srgb, srgb_to_linear};
use crate::RgbaImage;
use kurva_types::{ColorRgb, Point2D, VectorGraph};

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
    let ink = graph
        .palette
        .last()
        .copied()
        .unwrap_or(ColorRgb::new(28, 30, 34));
    let ink_lin = [
        srgb_to_linear(ink.r),
        srgb_to_linear(ink.g),
        srgb_to_linear(ink.b),
    ];

    let mut cov_buf = vec![0.0_f64; total];
    for chain in &graph.chains {
        let Some(sw) = chain.stroke_width else {
            continue;
        };
        let half_w = (sw * 0.5).max(0.5);
        let pts = flatten_chain_pts(chain);
        for win in pts.windows(2) {
            splat_capsule(&mut cov_buf, width, height, win[0], win[1], half_w);
        }
    }

    let mut data = Vec::with_capacity(total * 4);
    for a in cov_buf {
        let t = a.clamp(0.0, 1.0);
        let r = bg_lin[0] * (1.0 - t) + ink_lin[0] * t;
        let g = bg_lin[1] * (1.0 - t) + ink_lin[1] * t;
        let b = bg_lin[2] * (1.0 - t) + ink_lin[2] * t;
        data.push(linear_to_srgb(r));
        data.push(linear_to_srgb(g));
        data.push(linear_to_srgb(b));
        data.push(255);
    }
    RgbaImage {
        width,
        height,
        data,
    }
}

fn flatten_chain_pts(chain: &kurva_types::GraphChain) -> Vec<Point2D<f64>> {
    if chain.segments.is_empty() {
        return chain.samples.clone();
    }
    let mut pts = Vec::with_capacity(chain.segments.len() * 8 + 1);
    pts.push(chain.segments[0].p0);
    for seg in &chain.segments {
        for step in 1..=8 {
            let t = step as f64 / 8.0;
            let u = 1.0 - t;
            let x = u * u * u * seg.p0.x
                + 3.0 * u * u * t * seg.p1.x
                + 3.0 * u * t * t * seg.p2.x
                + t * t * t * seg.p3.x;
            let y = u * u * u * seg.p0.y
                + 3.0 * u * u * t * seg.p1.y
                + 3.0 * u * t * t * seg.p2.y
                + t * t * t * seg.p3.y;
            pts.push(Point2D::new(x, y));
        }
    }
    pts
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
