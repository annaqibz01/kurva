//! Band-only linear sRGB 2-color / 3-color simplex unmixing along label boundaries.

use kurva_types::{ColorRgb, UnmixSample, TRANSPARENT_INDEX};

use crate::colorspace::{srgb_to_linear_rgb, WorkingBuffer};

/// Compute sub-pixel unmixing weights exclusively on opaque boundary pixels (`O(perimeter)`).
pub fn compute_boundary_unmix(
    buf: &WorkingBuffer,
    palette_rgb: &[ColorRgb],
    indices: &[u8],
) -> Vec<UnmixSample> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 || palette_rgb.len() <= 1 {
        return Vec::new();
    }

    let lut = crate::colorspace::srgb_lut();
    let palette_lin: Vec<[f32; 3]> = palette_rgb.iter().map(|&c| srgb_to_linear_rgb(c)).collect();
    let mut samples = Vec::new();
    let mut nb_buf = [0u8; 8];

    for y in 0..h {
        let row = y * w;
        if y > 0 && y + 1 < h {
            let prev = &indices[row - w..row];
            let curr = &indices[row..row + w];
            let next = &indices[row + w..row + 2 * w];
            push_unmix_at(
                0,
                y,
                w,
                h,
                buf,
                indices,
                lut,
                &palette_lin,
                &mut nb_buf,
                &mut samples,
            );
            for x in 1..(w - 1) {
                let cur = curr[x];
                if cur == TRANSPARENT_INDEX {
                    continue;
                }
                if curr[x - 1] == cur
                    && curr[x + 1] == cur
                    && prev[x] == cur
                    && next[x] == cur
                    && prev[x - 1] == cur
                    && prev[x + 1] == cur
                    && next[x - 1] == cur
                    && next[x + 1] == cur
                {
                    continue;
                }
                let nb_len = gather_distinct_neighbors(x, y, w, h, indices, cur, &mut nb_buf);
                if nb_len == 0 {
                    continue;
                }
                let [r8, g8, b8] = buf.srgb[row + x];
                let px = [lut[r8 as usize], lut[g8 as usize], lut[b8 as usize]];
                if let Some(s) =
                    unmix_pixel(x as u32, y as u32, px, cur, &nb_buf[..nb_len], &palette_lin)
                {
                    samples.push(s);
                }
            }
            push_unmix_at(
                w - 1,
                y,
                w,
                h,
                buf,
                indices,
                lut,
                &palette_lin,
                &mut nb_buf,
                &mut samples,
            );
        } else {
            for x in 0..w {
                push_unmix_at(
                    x,
                    y,
                    w,
                    h,
                    buf,
                    indices,
                    lut,
                    &palette_lin,
                    &mut nb_buf,
                    &mut samples,
                );
            }
        }
    }

    samples
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_unmix_at(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    buf: &WorkingBuffer,
    indices: &[u8],
    lut: &[f32; 256],
    palette_lin: &[[f32; 3]],
    nb_buf: &mut [u8; 8],
    samples: &mut Vec<UnmixSample>,
) {
    let idx = y * w + x;
    let cur = indices[idx];
    if cur == TRANSPARENT_INDEX {
        return;
    }
    let nb_len = gather_distinct_neighbors(x, y, w, h, indices, cur, nb_buf);
    if nb_len == 0 {
        return;
    }
    let [r8, g8, b8] = buf.srgb[idx];
    let px = [lut[r8 as usize], lut[g8 as usize], lut[b8 as usize]];
    if let Some(s) = unmix_pixel(x as u32, y as u32, px, cur, &nb_buf[..nb_len], palette_lin) {
        samples.push(s);
    }
}

#[inline]
fn gather_distinct_neighbors(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    indices: &[u8],
    cur: u8,
    out: &mut [u8; 8],
) -> usize {
    let mut len = 0usize;
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);

    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            if nx == x && ny == y {
                continue;
            }
            let nl = indices[row + nx];
            if nl != cur && nl != TRANSPARENT_INDEX && !out[..len].contains(&nl) && len < 8 {
                out[len] = nl;
                len += 1;
            }
        }
    }
    out[..len].sort_unstable();
    len
}

fn unmix_pixel(
    x: u32,
    y: u32,
    px: [f32; 3],
    primary: u8,
    neighbors: &[u8],
    palette_lin: &[[f32; 3]],
) -> Option<UnmixSample> {
    let a = palette_lin[primary as usize];
    let mut best_sec = neighbors[0];
    let mut best_t = 0.0f32;
    let mut best_res = f32::INFINITY;

    for &sec in neighbors {
        let b = palette_lin[sec as usize];
        let (t, res) = project_2color(px, a, b);
        if res < best_res {
            best_res = res;
            best_sec = sec;
            best_t = t;
        }
    }

    // Attempt 3-color simplex unmixing near triple junctions when 2-color error is noticeable.
    if best_res > 0.045 && neighbors.len() >= 2 {
        let mut best_3 = None;
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                let s1 = neighbors[i];
                let s2 = neighbors[j];
                let (w0, w1, w2, res) =
                    project_3color(px, a, palette_lin[s1 as usize], palette_lin[s2 as usize]);
                if res + 0.01 < best_res {
                    best_res = res;
                    best_3 = Some((s1, s2, w0, w1, w2, res));
                }
            }
        }
        if let Some((s1, s2, w0, w1, w2, res)) = best_3 {
            if w0.is_finite() && w1.is_finite() && w2.is_finite() && res.is_finite() {
                return Some(UnmixSample {
                    x,
                    y,
                    primary,
                    secondary: s1,
                    tertiary: Some(s2),
                    w_primary: w0,
                    w_secondary: w1,
                    w_tertiary: w2,
                    residual: res,
                });
            }
        }
    }

    // Emit sample when blend weight meaningfully deviates from solid primary.
    if best_t > 0.04 && best_t < 0.999 && best_res.is_finite() {
        Some(UnmixSample {
            x,
            y,
            primary,
            secondary: best_sec,
            tertiary: None,
            w_primary: 1.0 - best_t,
            w_secondary: best_t,
            w_tertiary: 0.0,
            residual: best_res,
        })
    } else {
        None
    }
}

#[inline]
fn project_2color(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if denom > 1e-8 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rx = a[0] + t * ab[0] - p[0];
    let ry = a[1] + t * ab[1] - p[1];
    let rz = a[2] + t * ab[2] - p[2];
    (t, (rx * rx + ry * ry + rz * rz).sqrt())
}

/// Solve clamped barycentric coordinates inside triangle `(a, b, c)` in linear sRGB.
fn project_3color(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, f32, f32, f32) {
    let v0 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v1 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let v2 = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];

    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-8 {
        return (1.0, 0.0, 0.0, f32::INFINITY);
    }

    let mut w1 = (d11 * d20 - d01 * d21) / denom;
    let mut w2 = (d00 * d21 - d01 * d20) / denom;
    let mut w0 = 1.0 - w1 - w2;

    w0 = w0.clamp(0.0, 1.0);
    w1 = w1.clamp(0.0, 1.0);
    w2 = w2.clamp(0.0, 1.0);
    let sum = w0 + w1 + w2;
    if sum <= 1e-8 {
        return (1.0, 0.0, 0.0, f32::INFINITY);
    }
    w0 /= sum;
    w1 /= sum;
    w2 /= sum;

    let rx = w0 * a[0] + w1 * b[0] + w2 * c[0] - p[0];
    let ry = w0 * a[1] + w1 * b[1] + w2 * c[1] - p[1];
    let rz = w0 * a[2] + w1 * b[2] + w2 * c[2] - p[2];
    (w0, w1, w2, (rx * rx + ry * ry + rz * rz).sqrt())
}

#[inline]
fn dot3(u: [f32; 3], v: [f32; 3]) -> f32 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}
