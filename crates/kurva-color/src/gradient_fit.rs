//! Oklab linear/radial gradient regression and RAG layer ordering for VectorGraph.

use crate::gradient_fit_geom::{
    fit_radial, passes_p95_guard, point_in_region, project_region_extremes, region_bbox,
};
use crate::oklab;
use kurva_types::{ColorRgb, FillStyle, Point2D, VectorGraph};

/// Fits analytical linear or radial Oklab gradients to `VectorGraph` regions
/// whenever gradient fit reduces Oklab RMSE by >= 25% over flat solid fill,
/// and orders regions back-to-front by area (RAG figure-ground depth ordering).
pub fn fit_graph_gradients(
    graph: &mut VectorGraph,
    rgba_bytes: &[u8],
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 || rgba_bytes.len() != width * height * 4 {
        return;
    }
    let mut samples_by_region: Vec<Vec<(f64, f64, [f32; 3])>> =
        vec![Vec::new(); graph.regions.len()];

    for (r_idx, samples_slot) in samples_by_region.iter_mut().enumerate() {
        let Some((x0, y0, x1, y1)) = region_bbox(graph, r_idx, width, height) else {
            continue;
        };
        let step_x = ((x1 - x0) / 96).max(1);
        let step_y = ((y1 - y0) / 96).max(1);
        let mut pts = Vec::new();
        let mut py = y0;
        while py < y1 {
            let mut px = x0;
            while px < x1 {
                let fx = px as f64 + 0.5;
                let fy = py as f64 + 0.5;
                if point_in_region(graph, &graph.regions[r_idx], fx, fy) {
                    let off = (py * width + px) * 4;
                    if rgba_bytes[off + 3] >= 128 {
                        let lab = oklab::from_srgb(ColorRgb::new(
                            rgba_bytes[off],
                            rgba_bytes[off + 1],
                            rgba_bytes[off + 2],
                        ));
                        pts.push((fx, fy, lab));
                    }
                }
                px += step_x;
            }
            py += step_y;
        }
        *samples_slot = pts;
    }

    for (r_idx, pts) in samples_by_region.iter().enumerate() {
        if pts.len() >= 12 {
            let candidate = fit_region_gradient(pts).or_else(|| {
                let n = pts.len() as f64;
                let m = pts.iter().fold([0.0_f64; 3], |a, p| {
                    [
                        a[0] + f64::from(p.2[0]),
                        a[1] + f64::from(p.2[1]),
                        a[2] + f64::from(p.2[2]),
                    ]
                });
                let mean_lab = [m[0] / n, m[1] / n, m[2] / n];
                crate::mumford_shah::fit_mumford_shah_gradient(pts)
                    .filter(|f| passes_p95_guard(pts, mean_lab, f))
            });
            if let Some(mut fill) = candidate {
                project_region_extremes(graph, &graph.regions[r_idx], &mut fill);
                graph.regions[r_idx].fill = fill;
            }
        }
    }

    // RAG figure-ground depth ordering: largest regions first (background), smallest on top.
    graph.regions.sort_by(|a, b| {
        b.signed_area
            .abs()
            .total_cmp(&a.signed_area.abs())
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Fits a linear or radial Oklab gradient to `(x, y, lab)` samples if it reduces RMSE >= 25%.
pub fn fit_region_gradient(pts: &[(f64, f64, [f32; 3])]) -> Option<FillStyle> {
    if pts.len() < 6 {
        return None;
    }
    let n = pts.len() as f64;
    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    let mut mean_lab = [0.0_f64; 3];
    for &(x, y, lab) in pts {
        mean_x += x;
        mean_y += y;
        mean_lab[0] += f64::from(lab[0]);
        mean_lab[1] += f64::from(lab[1]);
        mean_lab[2] += f64::from(lab[2]);
    }
    mean_x /= n;
    mean_y /= n;
    mean_lab[0] /= n;
    mean_lab[1] /= n;
    mean_lab[2] /= n;

    let mut solid_mse = 0.0_f64;
    for &(_, _, lab) in pts {
        solid_mse += (f64::from(lab[0]) - mean_lab[0]).powi(2)
            + (f64::from(lab[1]) - mean_lab[1]).powi(2)
            + (f64::from(lab[2]) - mean_lab[2]).powi(2);
    }
    let solid_rmse = (solid_mse / n).sqrt();
    if solid_rmse < 0.015 {
        return None;
    }

    let lin = fit_linear(pts, mean_x, mean_y, mean_lab);
    let rad = fit_radial(pts, mean_x, mean_y);

    let (best_rmse, best_fill) = match (lin, rad) {
        (Some((rl, fl)), Some((rr, fr))) => {
            if rl <= rr {
                (rl, fl)
            } else {
                (rr, fr)
            }
        }
        (Some((rl, fl)), None) => (rl, fl),
        (None, Some((rr, fr))) => (rr, fr),
        (None, None) => return None,
    };

    if best_rmse <= solid_rmse * 0.75 && passes_p95_guard(pts, mean_lab, &best_fill) {
        Some(best_fill)
    } else {
        None
    }
}

fn fit_linear(
    pts: &[(f64, f64, [f32; 3])],
    mx: f64,
    my: f64,
    mlab: [f64; 3],
) -> Option<(f64, FillStyle)> {
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut sxl = [0.0_f64; 3];
    let mut syl = [0.0_f64; 3];

    for &(x, y, lab) in pts {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
        for c in 0..3 {
            let dl = f64::from(lab[c]) - mlab[c];
            sxl[c] += dx * dl;
            syl[c] += dy * dl;
        }
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1.0e-9 {
        return None;
    }
    let mut gx = [0.0_f64; 3];
    let mut gy = [0.0_f64; 3];
    for c in 0..3 {
        gx[c] = (syy * sxl[c] - sxy * syl[c]) / det;
        gy[c] = (-sxy * sxl[c] + sxx * syl[c]) / det;
    }
    let best_c = (0..3)
        .max_by(|&a, &b| {
            let na = gx[a] * gx[a] + gy[a] * gy[a];
            let nb = gx[b] * gx[b] + gy[b] * gy[b];
            na.total_cmp(&nb)
        })
        .unwrap_or(0);
    let (dir_x, dir_y) = (gx[best_c], gy[best_c]);
    let norm = (dir_x * dir_x + dir_y * dir_y).sqrt();
    if norm < 1.0e-9 || !norm.is_finite() {
        return None;
    }
    let (ux, uy) = (dir_x / norm, dir_y / norm);

    let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut mse = 0.0_f64;
    for &(x, y, lab) in pts {
        let dx = x - mx;
        let dy = y - my;
        let t = dx * ux + dy * uy;
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        for c in 0..3 {
            let pred = mlab[c] + gx[c] * dx + gy[c] * dy;
            mse += (f64::from(lab[c]) - pred).powi(2);
        }
    }
    if (t_max - t_min) < 1.0 {
        return None;
    }
    let rmse = (mse / pts.len() as f64).sqrt();
    let eval_stop = |t: f64| -> ColorRgb {
        let px = t * ux;
        let py = t * uy;
        oklab::to_srgb([
            (mlab[0] + gx[0] * px + gy[0] * py) as f32,
            (mlab[1] + gx[1] * px + gy[1] * py) as f32,
            (mlab[2] + gx[2] * px + gy[2] * py) as f32,
        ])
    };
    let start = Point2D::new(mx + t_min * ux, my + t_min * uy);
    let end = Point2D::new(mx + t_max * ux, my + t_max * uy);
    let span = t_max - t_min;
    let stops = [0.0, 0.25, 0.5, 0.75, 1.0]
        .into_iter()
        .map(|s| {
            let target_t = t_min + s * span;
            let half_win = if s == 0.0 || s == 1.0 {
                span * 0.03
            } else {
                span * 0.08
            };
            let mut sum = [0.0_f64; 3];
            let mut cnt = 0_usize;
            for &(x, y, lab) in pts {
                let t = (x - mx) * ux + (y - my) * uy;
                if (t - target_t).abs() <= half_win {
                    sum[0] += f64::from(lab[0]);
                    sum[1] += f64::from(lab[1]);
                    sum[2] += f64::from(lab[2]);
                    cnt += 1;
                }
            }
            let c = if cnt > 0 {
                let inv = 1.0 / cnt as f64;
                oklab::to_srgb([
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                ])
            } else {
                eval_stop(target_t)
            };
            (s, c)
        })
        .collect();
    Some((
        rmse,
        FillStyle::LinearGradient {
            start,
            end,
            stops,
            opacity: 1.0,
        },
    ))
}
