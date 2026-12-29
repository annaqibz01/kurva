//! Dual-space color conversions (sRGB <-> Linear sRGB <-> Oklab) and premultiplied RGBA buffers.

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

/// Convert 8-bit sRGB directly to Oklab.
#[inline]
pub fn srgb_to_oklab(c: ColorRgb) -> Oklab {
    linear_to_oklab(
        srgb_u8_to_linear(c.r),
        srgb_u8_to_linear(c.g),
        srgb_u8_to_linear(c.b),
    )
}

/// Convert 8-bit sRGB to linear sRGB `[r, g, b]`.
#[inline]
pub fn srgb_to_linear_rgb(c: ColorRgb) -> [f32; 3] {
    [
        srgb_u8_to_linear(c.r),
        srgb_u8_to_linear(c.g),
        srgb_u8_to_linear(c.b),
    ]
}

/// Dual-space raster buffer holding premultiplied linear sRGB, Oklab, and straight alpha.
#[derive(Debug, Clone)]
pub struct WorkingBuffer {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Straight 8-bit alpha coverage (`0..=255`).
    pub alpha: Vec<u8>,
    /// Straight linear sRGB per pixel (used for palette reconstruction and unmixing).
    pub linear_rgb: Vec<[f32; 3]>,
    /// Perceptual Oklab per pixel (computed on unpremultiplied color for accurate hues).
    pub oklab: Vec<Oklab>,
}

impl WorkingBuffer {
    /// Validate dimensions and convert an `image::RgbaImage` into a `WorkingBuffer`.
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

        let lut = build_srgb_lut();
        let mut alpha = Vec::with_capacity(len);
        let mut linear_rgb = Vec::with_capacity(len);
        let mut oklab = Vec::with_capacity(len);

        for px in rgba.pixels() {
            let [r8, g8, b8, a8] = px.0;
            let lr = lut[r8 as usize];
            let lg = lut[g8 as usize];
            let lb = lut[b8 as usize];
            alpha.push(a8);
            linear_rgb.push([lr, lg, lb]);
            oklab.push(linear_to_oklab(lr, lg, lb));
        }

        Ok(Self {
            width,
            height,
            alpha,
            linear_rgb,
            oklab,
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

    /// Refresh `linear_rgb` from the current `oklab` array after denoising.
    pub fn sync_linear_from_oklab(&mut self) {
        for (lin, &lab) in self.linear_rgb.iter_mut().zip(self.oklab.iter()) {
            *lin = oklab_to_linear(lab);
        }
    }
}
