//! Bradley-Roth O(N) integral-image adaptive thresholding for uneven line-art scans.

use crate::error::ColorError;
use kurva_types::ColorRgb;

/// Binarizes an interleaved RGB8 buffer into a foreground stroke mask (`1` = ink, `0` = bg)
/// using a `u64` summed-area table (Bradley & Roth 2007).
pub fn binarize_adaptive_bradley_roth(
    rgb_bytes: &[u8],
    width: usize,
    height: usize,
    window_radius: usize,
    threshold_pct: f64,
) -> Result<Vec<u8>, ColorError> {
    if width == 0 || height == 0 || window_radius == 0 || !threshold_pct.is_finite() {
        return Err(ColorError::InvalidBufferSize);
    }
    let total = width
        .checked_mul(height)
        .ok_or(ColorError::InvalidBufferSize)?;
    let expected = total.checked_mul(3).ok_or(ColorError::InvalidBufferSize)?;
    if rgb_bytes.len() != expected {
        return Err(ColorError::InvalidBufferSize);
    }

    let mut luma = Vec::with_capacity(total);
    for px in rgb_bytes.as_chunks::<3>().0 {
        let y =
            (299_u32 * u32::from(px[0]) + 587_u32 * u32::from(px[1]) + 114_u32 * u32::from(px[2]))
                / 1000;
        luma.push(y as u8);
    }

    let sat_w = width + 1;
    let mut sat = vec![0_u64; sat_w * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0_u64;
        let row_off = y * width;
        let sat_cur = (y + 1) * sat_w;
        let sat_prev = y * sat_w;
        for x in 0..width {
            row_sum += u64::from(luma[row_off + x]);
            sat[sat_cur + x + 1] = sat[sat_prev + x + 1] + row_sum;
        }
    }

    let factor = (1.0 - threshold_pct / 100.0).clamp(0.05, 0.99);
    let mut mask = vec![0_u8; total];
    for y in 0..height {
        let y0 = y.saturating_sub(window_radius);
        let y1 = (y + window_radius).min(height - 1);
        for x in 0..width {
            let x0 = x.saturating_sub(window_radius);
            let x1 = (x + window_radius).min(width - 1);
            let count = (x1 - x0 + 1) * (y1 - y0 + 1);
            let sum = sat[(y1 + 1) * sat_w + (x1 + 1)] + sat[y0 * sat_w + x0]
                - sat[(y1 + 1) * sat_w + x0]
                - sat[y0 * sat_w + (x1 + 1)];
            let idx = y * width + x;
            if (f64::from(luma[idx]) * count as f64) < (sum as f64 * factor) {
                mask[idx] = 1;
            }
        }
    }
    Ok(mask)
}

/// Estimates representative foreground ink and background paper colors from a binary mask.
pub fn estimate_ink_and_bg_colors(rgb_bytes: &[u8], stroke_mask: &[u8]) -> (ColorRgb, ColorRgb) {
    let mut ink_sum = [0_u64; 3];
    let mut ink_n = 0_u64;
    let mut bg_sum = [0_u64; 3];
    let mut bg_n = 0_u64;
    for (px, &m) in rgb_bytes.as_chunks::<3>().0.iter().zip(stroke_mask.iter()) {
        if m != 0 {
            ink_sum[0] += u64::from(px[0]);
            ink_sum[1] += u64::from(px[1]);
            ink_sum[2] += u64::from(px[2]);
            ink_n += 1;
        } else {
            bg_sum[0] += u64::from(px[0]);
            bg_sum[1] += u64::from(px[1]);
            bg_sum[2] += u64::from(px[2]);
            bg_n += 1;
        }
    }
    let ink = ColorRgb::new(
        ink_sum[0].checked_div(ink_n).unwrap_or(28) as u8,
        ink_sum[1].checked_div(ink_n).unwrap_or(30) as u8,
        ink_sum[2].checked_div(ink_n).unwrap_or(34) as u8,
    );
    let bg = ColorRgb::new(
        bg_sum[0].checked_div(bg_n).unwrap_or(245) as u8,
        bg_sum[1].checked_div(bg_n).unwrap_or(245) as u8,
        bg_sum[2].checked_div(bg_n).unwrap_or(245) as u8,
    );
    (ink, bg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bradley_roth_recovers_dark_stroke_under_uneven_illumination() {
        let (w, h) = (64, 64);
        let mut rgb = vec![0_u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let ramp = (240.0 - (x + y) as f64 * 0.9).round() as u8;
                let v = if y == 32 && (8..56).contains(&x) {
                    25
                } else {
                    ramp
                };
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
            }
        }
        let mask = binarize_adaptive_bradley_roth(&rgb, w, h, 12, 12.0).unwrap();
        assert_eq!(mask[32 * w + 12], 1);
        assert_eq!(mask[32 * w + 50], 1);
        assert_eq!(mask[8 * w + 8], 0);
        assert_eq!(mask[56 * w + 56], 0);
        let (ink, bg) = estimate_ink_and_bg_colors(&rgb, &mask);
        assert!(ink.r < 50 && bg.r > 160);
    }
}
