//! Safe-Rust Structure-of-Arrays (SoA) Oklab buffer for LLVM SIMD auto-vectorization.

use crate::oklab::linearise;

/// Fixed SIMD lane width for chunked SoA Oklab kernels.
pub const CHUNK: usize = 8;

/// Planar Structure-of-Arrays Oklab buffer (`L`, `a`, `b` stored in contiguous `f32` planes).
#[derive(Debug, Clone, PartialEq)]
pub struct OklabSoaBuffer {
    pub l: Vec<f32>,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl OklabSoaBuffer {
    /// Convert interleaved RGB8 bytes into a planar [`OklabSoaBuffer`] using fixed `CHUNK = 8` lanes.
    pub fn from_rgb_bytes(rgb: &[u8], width: usize, height: usize) -> Option<Self> {
        let pixels = width.checked_mul(height)?;
        let expected_bytes = pixels.checked_mul(3)?;
        if rgb.len() != expected_bytes {
            return None;
        }
        let mut l = vec![0.0_f32; pixels];
        let mut a = vec![0.0_f32; pixels];
        let mut b = vec![0.0_f32; pixels];

        let chunks = pixels / CHUNK;
        for c in 0..chunks {
            let p_base = c * CHUNK;
            let b_base = p_base * 3;
            let mut lr = [0.0_f32; CHUNK];
            let mut lg = [0.0_f32; CHUNK];
            let mut lb = [0.0_f32; CHUNK];
            for k in 0..CHUNK {
                let off = b_base + k * 3;
                lr[k] = linearise(rgb[off]);
                lg[k] = linearise(rgb[off + 1]);
                lb[k] = linearise(rgb[off + 2]);
            }
            rgb_to_oklab_chunk(
                &lr,
                &lg,
                &lb,
                &mut l[p_base..p_base + CHUNK],
                &mut a[p_base..p_base + CHUNK],
                &mut b[p_base..p_base + CHUNK],
            );
        }

        for i in (chunks * CHUNK)..pixels {
            let off = i * 3;
            let (ol, oa, ob) = srgb_scalar_to_oklab(
                linearise(rgb[off]),
                linearise(rgb[off + 1]),
                linearise(rgb[off + 2]),
            );
            l[i] = ol;
            a[i] = oa;
            b[i] = ob;
        }

        Some(Self {
            l,
            a,
            b,
            width,
            height,
        })
    }

    /// Build a planar [`OklabSoaBuffer`] from an AoS `&[[f32; 3]]` slice.
    pub fn from_aos(lab: &[[f32; 3]], width: usize, height: usize) -> Option<Self> {
        let pixels = width.checked_mul(height)?;
        if lab.len() != pixels {
            return None;
        }
        let mut l = Vec::with_capacity(pixels);
        let mut a = Vec::with_capacity(pixels);
        let mut b = Vec::with_capacity(pixels);
        for &[pl, pa, pb] in lab {
            l.push(pl);
            a.push(pa);
            b.push(pb);
        }
        Some(Self {
            l,
            a,
            b,
            width,
            height,
        })
    }

    /// Convert back to AoS `Vec<[f32; 3]>`.
    pub fn to_aos(&self) -> Vec<[f32; 3]> {
        self.l
            .iter()
            .zip(self.a.iter())
            .zip(self.b.iter())
            .map(|((&l, &a), &b)| [l, a, b])
            .collect()
    }

    /// Compute squared perceptual Oklab distance for a fixed `CHUNK = 8` lane slice.
    #[inline]
    pub fn delta_e_sq_chunk(&self, start: usize, target: [f32; 3], out: &mut [f32; CHUNK]) {
        let l_slice = &self.l[start..start + CHUNK];
        let a_slice = &self.a[start..start + CHUNK];
        let b_slice = &self.b[start..start + CHUNK];
        for k in 0..CHUNK {
            let dl = l_slice[k] - target[0];
            let da = a_slice[k] - target[1];
            let db = b_slice[k] - target[2];
            out[k] = dl * dl + da * da + db * db;
        }
    }

    /// Compute squared perceptual Oklab distance from every pixel to `target`.
    pub fn delta_e_sq_to_target(&self, target: [f32; 3]) -> Vec<f32> {
        let pixels = self.l.len();
        let mut out = vec![0.0_f32; pixels];
        let chunks = pixels / CHUNK;
        let mut lane = [0.0_f32; CHUNK];
        for c in 0..chunks {
            let base = c * CHUNK;
            self.delta_e_sq_chunk(base, target, &mut lane);
            out[base..base + CHUNK].copy_from_slice(&lane);
        }
        let tail = chunks * CHUNK;
        for (((dst, &l), &a), &b) in out[tail..]
            .iter_mut()
            .zip(&self.l[tail..])
            .zip(&self.a[tail..])
            .zip(&self.b[tail..])
        {
            let dl = l - target[0];
            let da = a - target[1];
            let db = b - target[2];
            *dst = dl * dl + da * da + db * db;
        }
        out
    }
}

/// Separable `O(N)` box-mean accumulation kernel for a single planar `f32` channel.
pub fn box_mean_channel(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if width == 0 || height == 0 || src.len() != width * height || radius == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0.0_f32; src.len()];
    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        let dst = &mut horiz[y * width..(y + 1) * width];
        for (x, slot) in dst.iter_mut().enumerate() {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(width);
            let sum: f32 = row[x0..x1].iter().copied().sum();
            *slot = sum / (x1 - x0) as f32;
        }
    }
    let mut out = vec![0.0_f32; src.len()];
    for y in 0..height {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(height);
        let inv = 1.0 / (y1 - y0) as f32;
        let dst = &mut out[y * width..(y + 1) * width];
        for yy in y0..y1 {
            let hrow = &horiz[yy * width..(yy + 1) * width];
            for (d, &v) in dst.iter_mut().zip(hrow.iter()) {
                *d += v;
            }
        }
        for d in dst.iter_mut() {
            *d *= inv;
        }
    }
    out
}

#[inline]
fn rgb_to_oklab_chunk(
    lr: &[f32; CHUNK],
    lg: &[f32; CHUNK],
    lb: &[f32; CHUNK],
    out_l: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    for k in 0..CHUNK {
        let (l, a, b) = srgb_scalar_to_oklab(lr[k], lg[k], lb[k]);
        out_l[k] = l;
        out_a[k] = a;
        out_b[k] = b;
    }
}

#[inline(always)]
fn srgb_scalar_to_oklab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    (
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oklab;
    use kurva_types::ColorRgb;

    #[test]
    fn soa_buffer_matches_scalar_oklab_across_tail_widths() {
        let (w, h) = (13, 5); // 65 pixels = 8 * 8 + 1 tail
        let mut rgb = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            rgb.push(((i * 37) % 256) as u8);
            rgb.push(((i * 73 + 19) % 256) as u8);
            rgb.push(((i * 113 + 7) % 256) as u8);
        }
        let soa = OklabSoaBuffer::from_rgb_bytes(&rgb, w, h).expect("valid dimensions");
        let target = oklab::from_srgb(ColorRgb::new(120, 40, 200));
        let dist_sq = soa.delta_e_sq_to_target(target);
        for i in 0..(w * h) {
            let scalar =
                oklab::from_srgb(ColorRgb::new(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]));
            assert!((soa.l[i] - scalar[0]).abs() < 1e-5);
            assert!((soa.a[i] - scalar[1]).abs() < 1e-5);
            assert!((soa.b[i] - scalar[2]).abs() < 1e-5);
            let d = oklab::delta_e_ok(scalar, target);
            assert!((dist_sq[i] - d * d).abs() < 1e-5);
        }
    }

    #[test]
    fn box_mean_preserves_constant_field() {
        let src = vec![0.42_f32; 11 * 7];
        let mean = box_mean_channel(&src, 11, 7, 2);
        assert!(mean.iter().all(|&v| (v - 0.42).abs() < 1e-5));
    }
}
