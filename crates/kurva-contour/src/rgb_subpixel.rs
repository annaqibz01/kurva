//! RGB and alpha-guided subpixel edge localization.
//!
//! Regular 2-material boundary vertices shift along the unit edge normal by
//! projecting straddling pixels onto the palette chord, or from alpha coverage
//! across opaque/transparent borders. High-valence junctions stay locked.

use crate::arena::{is_null, Arena};
use crate::error::ContourError;
use crate::scanline::EXTERIOR_COLOR;
use kurva_types::{ColorRgb, IndexedRaster};

/// Maximum RGB/alpha-guided normal displacement in pixels.
pub const MAX_RGB_SHIFT: f64 = 0.45;

#[derive(Clone, Copy)]
pub(crate) enum PixelBuffer<'a> {
    Rgb(&'a [u8]),
    Rgba(&'a [u8]),
}

impl<'a> PixelBuffer<'a> {
    pub(crate) fn channels(self) -> usize {
        match self {
            Self::Rgb(_) => 3,
            Self::Rgba(_) => 4,
        }
    }

    pub(crate) fn as_bytes(self) -> &'a [u8] {
        match self {
            Self::Rgb(bytes) | Self::Rgba(bytes) => bytes,
        }
    }

    fn sample_linear_rgb(self, w: usize, h: usize, fx: f64, fy: f64) -> [f64; 3] {
        let stride = self.channels();
        let bytes = self.as_bytes();
        let px = fx.floor().clamp(0.0, w.saturating_sub(1) as f64) as usize;
        let py = fy.floor().clamp(0.0, h.saturating_sub(1) as f64) as usize;
        let base = (py * w + px) * stride;
        [
            srgb_to_linear_u8(bytes.get(base).copied().unwrap_or(0)),
            srgb_to_linear_u8(bytes.get(base + 1).copied().unwrap_or(0)),
            srgb_to_linear_u8(bytes.get(base + 2).copied().unwrap_or(0)),
        ]
    }

    fn sample_alpha(self, w: usize, h: usize, fx: f64, fy: f64) -> Option<f64> {
        let Self::Rgba(bytes) = self else {
            return None;
        };
        let px = fx.floor().clamp(0.0, w.saturating_sub(1) as f64) as usize;
        let py = fy.floor().clamp(0.0, h.saturating_sub(1) as f64) as usize;
        bytes
            .get((py * w + px) * 4 + 3)
            .copied()
            .map(|a| f64::from(a) / 255.0)
    }
}

#[derive(Default, Clone)]
pub(crate) struct VertexStar {
    pub(crate) outgoing: Vec<u32>,
    faces: Vec<u32>,
    colors: Vec<u8>,
    touches_exterior: bool,
}

impl VertexStar {
    fn push_face(&mut self, face: u32) {
        if !is_null(face) && !self.faces.contains(&face) {
            self.faces.push(face);
        }
    }

    fn push_color(&mut self, color: u8) {
        if color == EXTERIOR_COLOR {
            self.touches_exterior = true;
        } else if !self.colors.contains(&color) {
            self.colors.push(color);
        }
    }

    pub(crate) fn is_locked(&self) -> bool {
        self.faces.len() >= 3
            || self.colors.len() >= 3
            || (self.touches_exterior && self.colors.len() >= 2)
    }
}

fn build_stars(arena: &Arena) -> Result<Vec<VertexStar>, ContourError> {
    let mut stars = vec![VertexStar::default(); arena.vertices.len()];
    for (idx, edge) in arena.halfedges.iter().enumerate() {
        let edge_id = u32::try_from(idx).map_err(|_| {
            ContourError::Topology("half-edge arena exhausted 32-bit handles".into())
        })?;
        let twin = arena.halfedge(edge.twin)?;
        let star = stars.get_mut(edge.origin as usize).ok_or_else(|| {
            ContourError::Topology(format!("half-edge {idx} starts outside the vertex arena"))
        })?;
        star.outgoing.push(edge_id);
        star.push_face(edge.face);
        star.push_face(twin.face);
        star.push_color(edge.color_left);
        star.push_color(twin.color_left);
    }
    Ok(stars)
}

static LINEAR_LUT: std::sync::LazyLock<[f64; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|channel| {
        let v = channel as f64 / 255.0;
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
});

#[inline]
fn srgb_to_linear_u8(channel: u8) -> f64 {
    LINEAR_LUT[channel as usize]
}

fn color_vec(c: ColorRgb) -> [f64; 3] {
    [
        srgb_to_linear_u8(c.r),
        srgb_to_linear_u8(c.g),
        srgb_to_linear_u8(c.b),
    ]
}

fn project_alpha(c: [f64; 3], a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if norm_sq <= 1.0e-9 {
        return None;
    }
    let cb = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    Some(((cb[0] * ab[0] + cb[1] * ab[1] + cb[2] * ab[2]) / norm_sq).clamp(0.0, 1.0))
}

fn edge_coverage(
    pixels: PixelBuffer<'_>,
    palette_lin: &[[f64; 3]],
    w: usize,
    h: usize,
    colors: (u8, u8),
    mid: (f64, f64),
    normal: (f64, f64),
) -> Option<f64> {
    let (p1x, p1y) = (mid.0 + 0.5 * normal.0, mid.1 + 0.5 * normal.1);
    let (p2x, p2y) = (mid.0 - 0.5 * normal.0, mid.1 - 0.5 * normal.1);
    match colors {
        (ca, EXTERIOR_COLOR) if ca != EXTERIOR_COLOR => pixels
            .sample_alpha(w, h, p1x, p1y)
            .zip(pixels.sample_alpha(w, h, p2x, p2y))
            .map(|(a, b)| 0.5 * (a + b)),
        (EXTERIOR_COLOR, cb) if cb != EXTERIOR_COLOR => pixels
            .sample_alpha(w, h, p1x, p1y)
            .zip(pixels.sample_alpha(w, h, p2x, p2y))
            .map(|(a, b)| 1.0 - 0.5 * (a + b)),
        (ca, cb) => {
            let pal_a = *palette_lin.get(ca as usize)?;
            let pal_b = *palette_lin.get(cb as usize)?;
            let s1 = pixels.sample_linear_rgb(w, h, p1x, p1y);
            let s2 = pixels.sample_linear_rgb(w, h, p2x, p2y);
            project_alpha(s1, pal_a, pal_b)
                .zip(project_alpha(s2, pal_a, pal_b))
                .map(|(a, b)| 0.5 * (a + b))
        }
    }
}

fn sample_index_at(raster: &IndexedRaster, x: f64, y: f64) -> Option<u8> {
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return None;
    }
    let px = x.floor() as usize;
    let py = y.floor() as usize;
    if px >= raster.width || py >= raster.height {
        return None;
    }
    raster.indices.get(py * raster.width + px).copied()
}

const CORRIDOR_GUARD_SHIFT: f64 = 0.12;

/// Displace regular 2-material and opaque/transparent boundary vertices using pixel intensities.
pub(crate) fn adjust_vertices_pixels(
    arena: &mut Arena,
    raster: &IndexedRaster,
    pixels: PixelBuffer<'_>,
) -> Result<(), ContourError> {
    let stars = build_stars(arena)?;
    let palette_lin: Vec<[f64; 3]> = raster.palette.iter().copied().map(color_vec).collect();
    let (max_x, max_y) = (raster.width as f64, raster.height as f64);
    let mut moves: Vec<(u32, f64, f64)> = Vec::new();

    for (v_idx, (vertex, star)) in arena.vertices.iter().zip(stars.iter()).enumerate() {
        if is_null(vertex.outgoing_halfedge) || star.is_locked() || star.outgoing.is_empty() {
            continue;
        }
        if vertex.x <= 0.0 || vertex.x >= max_x || vertex.y <= 0.0 || vertex.y >= max_y {
            continue;
        }

        let (mut sum_dx, mut sum_dy, mut count) = (0.0, 0.0, 0usize);
        for &edge_id in &star.outgoing {
            let edge = arena.halfedge(edge_id)?;
            let twin = arena.halfedge(edge.twin)?;
            let target = arena.vertex(edge.target)?;
            let (dx, dy) = (target.x - vertex.x, target.y - vertex.y);
            let len = dx.hypot(dy);
            if len <= 1.0e-9 {
                continue;
            }
            let (nx, ny) = (dy / len, -dx / len);
            let mid = (0.5 * (vertex.x + target.x), 0.5 * (vertex.y + target.y));
            let Some(alpha) = edge_coverage(
                pixels,
                &palette_lin,
                raster.width,
                raster.height,
                (edge.color_left, twin.color_left),
                mid,
                (nx, ny),
            ) else {
                continue;
            };
            let shift = (alpha - 0.5).clamp(-MAX_RGB_SHIFT, MAX_RGB_SHIFT);
            sum_dx += shift * (-nx);
            sum_dy += shift * (-ny);
            count += 1;
        }

        if count > 0 {
            let mut dx = (sum_dx / count as f64).clamp(-MAX_RGB_SHIFT, MAX_RGB_SHIFT);
            let mut dy = (sum_dy / count as f64).clamp(-MAX_RGB_SHIFT, MAX_RGB_SHIFT);
            let d_len = dx.hypot(dy);
            if d_len > CORRIDOR_GUARD_SHIFT {
                let (ux, uy) = (dx / d_len, dy / d_len);
                let near_mat = sample_index_at(raster, vertex.x + 0.6 * ux, vertex.y + 0.6 * uy);
                let far_mat = sample_index_at(raster, vertex.x + 1.5 * ux, vertex.y + 1.5 * uy);
                if near_mat.is_some() && near_mat != far_mat {
                    let scale = CORRIDOR_GUARD_SHIFT / d_len;
                    dx *= scale;
                    dy *= scale;
                }
            }
            if dx.is_finite()
                && dy.is_finite()
                && (dx.abs() > f64::EPSILON || dy.abs() > f64::EPSILON)
            {
                let handle = u32::try_from(v_idx).map_err(|_| {
                    ContourError::Topology("vertex arena exhausted 32-bit handles".into())
                })?;
                moves.push((handle, dx, dy));
            }
        }
    }

    for (handle, dx, dy) in moves {
        let vertex = arena.vertex_mut(handle)?;
        vertex.x += dx;
        vertex.y += dy;
    }

    let anchors: Vec<(f64, f64)> = arena.vertices.iter().map(|v| (v.x, v.y)).collect();
    crate::rgb_smooth::smooth_chains(arena, &stars, &anchors, max_x, max_y)?;
    Ok(())
}
