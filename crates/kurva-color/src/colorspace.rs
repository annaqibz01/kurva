//! sRGB-first raster buffer (`4 B/px`) with on-demand LUT linear sRGB, YCbCr, and Oklab helpers.

use std::sync::OnceLock;

use kurva_types::{ColorRgb, Oklab};

use crate::config::MAX_IMAGE_DIM;
use crate::error::ColorError;

/// Convert a single 8-bit sRGB channel to linear-light `[0.0, 1.0]`.
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Build a 256-entry sRGB-to-linear LUT for fast dense raster conversion.
pub fn build_srgb_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = srgb_u8_to_linear(i as u8);
        i += 1;
    }
    lut
}

/// Return a lazily-initialized static 256-entry sRGB-to-linear LUT (1 KiB).
#[inline]
pub fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(build_srgb_lut)
}

/// Convert a linear-light `[0.0, 1.0]` value to 8-bit sRGB with clamping and finite guard.
#[inline]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Convert linear sRGB triplet into perceptual Oklab (`f32`).
#[inline]
pub fn linear_to_oklab(r: f32, g: f32, b: f32) -> Oklab {
    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    Oklab::new(
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    )
}

/// Convert Oklab back to linear sRGB `[r, g, b]`.
#[inline]
pub fn oklab_to_linear(lab: Oklab) -> [f32; 3] {
    let l_ = lab.l + 0.396_337_78 * lab.a + 0.215_803_76 * lab.b;
    let m_ = lab.l - 0.105_561_346 * lab.a - 0.063_854_17 * lab.b;
    let s_ = lab.l - 0.089_484_18 * lab.a - 1.291_485_5 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let b = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// Convert Oklab color to 8-bit sRGB.
#[inline]
pub fn oklab_to_srgb(lab: Oklab) -> ColorRgb {
    let [r, g, b] = oklab_to_linear(lab);
    ColorRgb::new(
        linear_to_srgb_u8(r),
        linear_to_srgb_u8(g),
        linear_to_srgb_u8(b),
    )
}

/// Convert 8-bit sRGB directly to Oklab via the shared LUT.
#[inline]
pub fn srgb_to_oklab(c: ColorRgb) -> Oklab {
    let lut = srgb_lut();
    linear_to_oklab(lut[c.r as usize], lut[c.g as usize], lut[c.b as usize])
}

/// Convert raw `[r, g, b]` u8 triplet to Oklab via the shared LUT.
#[inline]
pub fn rgb_u8_to_oklab(c: [u8; 3]) -> Oklab {
    let lut = srgb_lut();
    linear_to_oklab(lut[c[0] as usize], lut[c[1] as usize], lut[c[2] as usize])
}

/// Convert 8-bit sRGB to linear sRGB `[r, g, b]` via the shared LUT.
#[inline]
pub fn srgb_to_linear_rgb(c: ColorRgb) -> [f32; 3] {
    let lut = srgb_lut();
    [lut[c.r as usize], lut[c.g as usize], lut[c.b as usize]]
}

/// Fast Rec.709-weighted sRGB luma normalized to `[0.0, 1.0]`.
#[inline]
pub fn luma_f32(c: [u8; 3]) -> f32 {
    (0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32) * (1.0 / 255.0)
}

/// Fast Rec.601 integer luma in `0..=255`.
#[inline]
pub fn luma_u8(c: [u8; 3]) -> u8 {
    ((77u32 * c[0] as u32 + 150u32 * c[1] as u32 + 29u32 * c[2] as u32) >> 8) as u8
}

/// Squared Euclidean distance between two 8-bit sRGB triplets (integer, zero float cost).
#[inline]
pub fn srgb_dist_sq(a: [u8; 3], b: [u8; 3]) -> u32 {
    let dr = a[0] as i32 - b[0] as i32;
    let dg = a[1] as i32 - b[1] as i32;
    let db = a[2] as i32 - b[2] as i32;
    (dr * dr + dg * dg + db * db) as u32
}

/// Chebyshev (`L_inf`) distance between two 8-bit sRGB triplets.
#[inline]
pub fn srgb_max_diff(a: [u8; 3], b: [u8; 3]) -> u8 {
    let dr = a[0].abs_diff(b[0]);
    let dg = a[1].abs_diff(b[1]);
    let db = a[2].abs_diff(b[2]);
    dr.max(dg).max(db)
}

/// Convert 8-bit sRGB `[r, g, b]` to normalized BT.601 YCbCr (`Y in [0,1]`, `Cb/Cr in [-0.5,0.5]`).
#[inline]
pub fn rgb_to_ycbcr(c: [u8; 3]) -> [f32; 3] {
    let r = c[0] as f32 * (1.0 / 255.0);
    let g = c[1] as f32 * (1.0 / 255.0);
    let b = c[2] as f32 * (1.0 / 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    [y, cb, cr]
}

/// Convert normalized BT.601 YCbCr (`Y in [0,1]`, `Cb/Cr in [-0.5,0.5]`) back to 8-bit sRGB.
#[inline]
pub fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> [u8; 3] {
    let r = (y + 1.402 * cr).clamp(0.0, 1.0);
    let g = (y - 0.344_136 * cb - 0.714_136 * cr).clamp(0.0, 1.0);
    let b = (y + 1.772 * cb).clamp(0.0, 1.0);
    [
        (r * 255.0 + 0.5) as u8,
        (g * 255.0 + 0.5) as u8,
        (b * 255.0 + 0.5) as u8,
    ]
}

/// Lean sRGB-first raster buffer (`4 bytes/pixel`: `srgb u8[3]` + `alpha u8`).
///
/// Linear sRGB and Oklab representations are computed on demand via the 1 KiB LUT so 2K images
/// stay compact and cache-friendly instead of allocating ~25 bytes/pixel upfront.
#[derive(Debug, Clone)]
pub struct WorkingBuffer {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Straight 8-bit sRGB triplets per pixel.
    pub srgb: Vec<[u8; 3]>,
    /// Straight 8-bit alpha coverage (`0..=255`).
    pub alpha: Vec<u8>,
}

impl WorkingBuffer {
    /// Validate dimensions and copy an `image::RgbaImage` into a lean `WorkingBuffer`.
    pub fn from_rgba(rgba: &image::RgbaImage) -> Result<Self, ColorError> {
        let (width, height) = rgba.dimensions();
        if width == 0 || height == 0 {
            return Err(ColorError::EmptyImage { width, height });
        }
        if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
            return Err(ColorError::DimensionOverflow { width, height });
        }
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(ColorError::DimensionOverflow { width, height })?;

        let raw = rgba.as_raw();
        let mut srgb = Vec::with_capacity(len);
        let mut alpha = Vec::with_capacity(len);
        for chunk in raw.as_chunks::<4>().0 {
            srgb.push([chunk[0], chunk[1], chunk[2]]);
            alpha.push(chunk[3]);
        }

        Ok(Self {
            width,
            height,
            srgb,
            alpha,
        })
    }

    /// Return total pixel count.
    #[inline]
    pub fn len(&self) -> usize {
        self.alpha.len()
    }

    /// Return `true` if the buffer contains zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.alpha.is_empty()
    }

    /// Convert pixel `idx` to linear sRGB via the shared 1 KiB LUT.
    #[inline]
    pub fn pixel_linear(&self, idx: usize) -> [f32; 3] {
        let lut = srgb_lut();
        let [r, g, b] = self.srgb[idx];
        [lut[r as usize], lut[g as usize], lut[b as usize]]
    }

    /// Convert pixel `idx` to perceptual Oklab on demand.
    #[inline]
    pub fn pixel_oklab(&self, idx: usize) -> Oklab {
        rgb_u8_to_oklab(self.srgb[idx])
    }
}
