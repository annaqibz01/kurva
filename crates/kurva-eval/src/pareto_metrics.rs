//! Pure geometric, perceptual, smoothness, editability, and topology metric kernels
//! for the 5-Dimensional Pareto Gate.

use kurva_types::{BezierSegment, Point2D, VectorGraph, VectorPath};

use crate::rasterizer::srgb_to_linear;
use crate::RgbaImage;

pub(crate) fn luma_lin(px: [u8; 4]) -> f64 {
    let a = f64::from(px[3]) / 255.0;
    let r = srgb_to_linear(px[0]) * a + (1.0 - a);
    let g = srgb_to_linear(px[1]) * a + (1.0 - a);
    let b = srgb_to_linear(px[2]) * a + (1.0 - a);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Computes linear-light `visRMSE` and window-averaged `SSIM` in `[0.0, 1.0]`.
pub fn compute_vis_rmse_and_ssim(reference: &RgbaImage, rendered: &RgbaImage) -> (f64, f64) {
    let w = reference.width.min(rendered.width);
    let h = reference.height.min(rendered.height);
    if w == 0 || h == 0 {
        return (0.0, 1.0);
    }
    let mut sq_sum = 0.0f64;
    let mut r_lum = vec![0.0f64; w * h];
    let mut v_lum = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = reference.get_pixel(x, y);
            let q = rendered.get_pixel(x, y);
            let rl = luma_lin(p);
            let vl = luma_lin(q);
            r_lum[y * w + x] = rl;
            v_lum[y * w + x] = vl;
            let ap = f64::from(p[3]) / 255.0;
            let aq = f64::from(q[3]) / 255.0;
            for c in 0..3 {
                let pr = srgb_to_linear(p[c]) * ap + (1.0 - ap);
                let vr = srgb_to_linear(q[c]) * aq + (1.0 - aq);
                sq_sum += (pr - vr).powi(2);
            }
        }
    }
    let vis_rmse = (sq_sum / (3.0 * (w * h) as f64)).sqrt();

    let win = if w >= 8 && h >= 8 { 8 } else { 4.min(w).min(h) };
    let (c1, c2) = (0.01_f64.powi(2), 0.03_f64.powi(2));
    let (mut ssim_sum, mut blocks) = (0.0f64, 0usize);
    for by in (0..=h - win).step_by(win.max(1)) {
        for bx in (0..=w - win).step_by(win.max(1)) {
            let n = (win * win) as f64;
            let (mut mx, mut my) = (0.0, 0.0);
            for dy in 0..win {
                for dx in 0..win {
                    let i = (by + dy) * w + (bx + dx);
                    mx += r_lum[i];
                    my += v_lum[i];
                }
            }
            mx /= n;
            my /= n;
            let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
            for dy in 0..win {
                for dx in 0..win {
                    let i = (by + dy) * w + (bx + dx);
                    let dxv = r_lum[i] - mx;
                    let dyv = v_lum[i] - my;
                    vx += dxv * dxv;
                    vy += dyv * dyv;
                    cov += dxv * dyv;
                }
            }
            vx /= n;
            vy /= n;
            cov /= n;
            let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
            let den = (mx * mx + my * my + c1) * (vx + vy + c2);
            ssim_sum += if den > 1.0e-12 { num / den } else { 1.0 };
            blocks += 1;
        }
    }
    let ssim = if blocks > 0 {
        (ssim_sum / blocks as f64).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    (vis_rmse, ssim)
}

fn seg_curvature(seg: &BezierSegment, t: f64) -> (Point2D<f64>, f64) {
    let u = 1.0 - t;
    let dx = 3.0
        * (u * u * (seg.p1.x - seg.p0.x)
            + 2.0 * u * t * (seg.p2.x - seg.p1.x)
            + t * t * (seg.p3.x - seg.p2.x));
    let dy = 3.0
        * (u * u * (seg.p1.y - seg.p0.y)
            + 2.0 * u * t * (seg.p2.y - seg.p1.y)
            + t * t * (seg.p3.y - seg.p2.y));
    let ddx = 6.0
        * (u * (seg.p2.x - 2.0 * seg.p1.x + seg.p0.x) + t * (seg.p3.x - 2.0 * seg.p2.x + seg.p1.x));
    let ddy = 6.0
        * (u * (seg.p2.y - 2.0 * seg.p1.y + seg.p0.y) + t * (seg.p3.y - 2.0 * seg.p2.y + seg.p1.y));
    let v2 = dx * dx + dy * dy;
    let v = v2.sqrt();
    let k = if v > 1.0e-3 {
        (dx * ddy - dy * ddx) / (v2 * v)
    } else {
        0.0
    };
    (seg.sample(t), if k.is_finite() { k } else { 0.0 })
}

/// Computes `(si_mvc_energy, max_dkappa_ds)` across `paths`.
pub fn compute_smoothness_metrics(paths: &[VectorPath]) -> (f64, f64) {
    let mut si_mvc_sum = 0.0f64;
    let mut max_dk = 0.0f64;
    for path in paths {
        if path.segments.is_empty() {
            continue;
        }
        let mut pts = Vec::with_capacity(path.segments.len() * 12);
        for seg in &path.segments {
            for step in 0..12 {
                let t = (step as f64 + 0.5) / 12.0;
                pts.push(seg_curvature(seg, t));
            }
        }
        let (mut len, mut mvc) = (0.0f64, 0.0f64);
        for w in pts.windows(2) {
            let ds = w[0].0.distance(w[1].0);
            if ds > 1.0e-3 {
                let dk = (w[1].1 - w[0].1) / ds;
                mvc += dk * dk * ds;
                max_dk = max_dk.max(dk.abs());
                len += ds;
            }
        }
        si_mvc_sum += len * len * len * mvc;
    }
    (si_mvc_sum, max_dk)
}

fn has_interior_extremum(a: f64, b: f64, c: f64) -> bool {
    let check_t = |t: f64| t.is_finite() && t > 0.05 && t < 0.95;
    if a.abs() <= 1.0e-9 {
        return b.abs() > 1.0e-9 && check_t(-c / b);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let sd = disc.sqrt();
    check_t((-b - sd) / (2.0 * a)) || check_t((-b + sd) / (2.0 * a))
}

/// Computes `(anchor_count, segment_count, extrema_compliance_pct, true_primitive_ratio, svg_bytes)`.
pub fn compute_editability_metrics(
    graph: &VectorGraph,
    svg_bytes: usize,
) -> (usize, usize, f64, f64, usize) {
    let mut seg_count = 0usize;
    let mut curved_segs = 0usize;
    let mut compliant_curved = 0usize;
    let mut prim_chains = 0usize;
    let mut non_empty_chains = 0usize;
    let mut anchor_count = graph.nodes.len();

    for ch in &graph.chains {
        if !ch.segments.is_empty() {
            non_empty_chains += 1;
            if !ch.primitives.is_empty() {
                prim_chains += 1;
            }
            seg_count += ch.segments.len();
            anchor_count += ch.segments.len().saturating_sub(1);
            for s in &ch.segments {
                let chord = s.p0.distance(s.p3);
                let bulge = ((s.p1.x - s.p0.x) * (s.p3.y - s.p0.y)
                    - (s.p1.y - s.p0.y) * (s.p3.x - s.p0.x))
                    .abs()
                    / chord.max(1.0e-9);
                if bulge > 0.15 {
                    curved_segs += 1;
                    let ax = s.p3.x - 3.0 * s.p2.x + 3.0 * s.p1.x - s.p0.x;
                    let bx = 2.0 * (s.p2.x - 2.0 * s.p1.x + s.p0.x);
                    let cx = s.p1.x - s.p0.x;
                    let ay = s.p3.y - 3.0 * s.p2.y + 3.0 * s.p1.y - s.p0.y;
                    let by = 2.0 * (s.p2.y - 2.0 * s.p1.y + s.p0.y);
                    let cy = s.p1.y - s.p0.y;
                    if !has_interior_extremum(ax, bx, cx) && !has_interior_extremum(ay, by, cy) {
                        compliant_curved += 1;
                    }
                }
            }
        }
    }
    let ext_pct = if curved_segs > 0 {
        100.0 * compliant_curved as f64 / curved_segs as f64
    } else {
        100.0
    };
    let prim_ratio = if non_empty_chains > 0 {
        prim_chains as f64 / non_empty_chains as f64
    } else {
        1.0
    };
    (anchor_count, seg_count, ext_pct, prim_ratio, svg_bytes)
}
