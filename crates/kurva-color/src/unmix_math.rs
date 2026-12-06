//! Dual linear-RGB and sRGB chord projection math for anti-aliasing unmixing.

use kurva_types::ColorRgb;

use crate::oklab;
use crate::region::dist_sq_oklab;

/// Maximum normalized residual in linear RGB `[0..1]` space (`~28/255`).
const LINEAR_RESIDUAL_TOL_SQ: f32 = (28.0 / 255.0) * (28.0 / 255.0);

/// Maximum normalized residual in sRGB `[0..1]` space (`~28/255`).
const SRGB_RESIDUAL_TOL_SQ: f32 = (28.0 / 255.0) * (28.0 / 255.0);

#[inline]
pub(crate) fn norm_srgb(c: ColorRgb) -> [f32; 3] {
    [
        f32::from(c.r) / 255.0,
        f32::from(c.g) / 255.0,
        f32::from(c.b) / 255.0,
    ]
}

#[inline]
pub(crate) fn linear_rgb(c: ColorRgb) -> [f32; 3] {
    [
        oklab::linearise(c.r),
        oklab::linearise(c.g),
        oklab::linearise(c.b),
    ]
}

fn project_segment(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> Option<(f32, f32)> {
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if norm_sq < 1e-6 {
        return None;
    }
    let cb = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let dot = cb[0] * ab[0] + cb[1] * ab[1] + cb[2] * ab[2];
    let alpha = (dot / norm_sq).clamp(0.0, 1.0);
    let res = [
        c[0] - (b[0] + alpha * ab[0]),
        c[1] - (b[1] + alpha * ab[1]),
        c[2] - (b[2] + alpha * ab[2]),
    ];
    let res_sq = res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
    Some((alpha, res_sq))
}

/// Projects `c` in both linear RGB and sRGB, selecting whichever model fits the
/// observed blending chord with lower perpendicular residual.
pub(crate) fn unmix_dual_pair(
    c_lin: [f32; 3],
    c_srgb: [f32; 3],
    candidates: &[u8],
    palette_lin: &[[f32; 3]],
    palette_srgb: &[[f32; 3]],
) -> Option<u8> {
    let mut best_score = f32::INFINITY;
    let mut best_label = 0_u8;

    for i in 0..candidates.len() {
        let la = candidates[i];
        let a_lin = palette_lin[usize::from(la)];
        let a_srgb = palette_srgb[usize::from(la)];
        for &lb in &candidates[(i + 1)..] {
            let b_lin = palette_lin[usize::from(lb)];
            let b_srgb = palette_srgb[usize::from(lb)];

            if let Some((alpha, res_sq)) = project_segment(c_srgb, a_srgb, b_srgb) {
                if res_sq <= SRGB_RESIDUAL_TOL_SQ {
                    let chosen = if alpha >= 0.5 { la } else { lb };
                    let chosen_srgb = if alpha >= 0.5 { a_srgb } else { b_srgb };
                    let end_sq = dist_sq_rgb(c_srgb, chosen_srgb);
                    let score = res_sq + 0.0015 * end_sq;
                    if score < best_score {
                        best_score = score;
                        best_label = chosen;
                    }
                }
            }
            if let Some((alpha, res_sq)) = project_segment(c_lin, a_lin, b_lin) {
                if res_sq <= LINEAR_RESIDUAL_TOL_SQ {
                    let chosen = if alpha >= 0.5 { la } else { lb };
                    let chosen_lin = if alpha >= 0.5 { a_lin } else { b_lin };
                    let end_sq = dist_sq_rgb(c_lin, chosen_lin);
                    // Break neutral/collinear ties toward perceptual sRGB (~128) rather than linear (~187).
                    let score = res_sq + 0.0005 + 0.0015 * end_sq;
                    if score < best_score {
                        best_score = score;
                        best_label = chosen;
                    }
                }
            }
        }
    }

    best_score.is_finite().then_some(best_label)
}

#[inline]
fn dist_sq_rgb(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

pub(crate) fn best_among_candidates(
    pixel_lab: [f32; 3],
    candidates: &[u8],
    palette_lab: &[[f32; 3]],
) -> u8 {
    let mut best = candidates[0];
    let mut best_d = f32::INFINITY;
    for &c in candidates {
        let d = dist_sq_oklab(pixel_lab, palette_lab[usize::from(c)]);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}
