//! H.264/HEVC-style directional adaptive 8x8 loop deblocking in YCbCr.

use crate::colorspace::{rgb_to_ycbcr, ycbcr_to_rgb, WorkingBuffer};

/// Apply directional adaptive loop deblocking across horizontal and vertical 8x8 block seams.
///
/// Uses the 4-pixel support `[p1, p0 | q0, q1]` perpendicular to each seam. Filtering triggers
/// only when both sides are internally flat relative to the seam jump, protecting true edges
/// that happen to align with an 8x8 grid boundary.
pub fn deblock_directional_8x8(buf: &mut WorkingBuffer, stroke_mask: &[bool], strength: f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 16 || h < 16 || strength <= 0.001 {
        return;
    }

    let alpha_y = (0.055 + 0.040 * strength).clamp(0.035, 0.16);
    let beta_y = (0.022 + 0.018 * strength).clamp(0.014, 0.075);
    let chroma_gain = (0.36 * strength).clamp(0.10, 0.50);
    let luma_gain = (0.18 * strength).clamp(0.05, 0.28);

    // Vertical block seams (x = 8, 16, 24, ...).
    for y in 0..h {
        let row = y * w;
        let mut x = 8usize;
        while x + 1 < w {
            filter_seam_4(
                buf,
                stroke_mask,
                [row + x - 2, row + x - 1, row + x, row + x + 1],
                alpha_y,
                beta_y,
                luma_gain,
                chroma_gain,
            );
            x += 8;
        }
    }

    // Horizontal block seams (y = 8, 16, 24, ...).
    let mut y = 8usize;
    while y + 1 < h {
        let r_p1 = (y - 2) * w;
        let r_p0 = (y - 1) * w;
        let r_q0 = y * w;
        let r_q1 = (y + 1) * w;
        for x in 0..w {
            filter_seam_4(
                buf,
                stroke_mask,
                [r_p1 + x, r_p0 + x, r_q0 + x, r_q1 + x],
                alpha_y,
                beta_y,
                luma_gain,
                chroma_gain,
            );
        }
        y += 8;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn filter_seam_4(
    buf: &mut WorkingBuffer,
    stroke_mask: &[bool],
    idx: [usize; 4],
    alpha_y: f32,
    beta_y: f32,
    luma_gain: f32,
    chroma_gain: f32,
) {
    let [p1, p0, q0, q1] = idx;
    if buf.alpha[p1] < 128 || buf.alpha[p0] < 128 || buf.alpha[q0] < 128 || buf.alpha[q1] < 128 {
        return;
    }
    if stroke_mask[p0] || stroke_mask[q0] {
        return;
    }

    let c_p1 = rgb_to_ycbcr(buf.srgb[p1]);
    let c_p0 = rgb_to_ycbcr(buf.srgb[p0]);
    let c_q0 = rgb_to_ycbcr(buf.srgb[q0]);
    let c_q1 = rgb_to_ycbcr(buf.srgb[q1]);

    let dp = (c_p1[0] - c_p0[0]).abs();
    let dq = (c_q1[0] - c_q0[0]).abs();
    let jump_y = (c_q0[0] - c_p0[0]).abs();

    let dy_step = if dp < beta_y && dq < beta_y && jump_y < alpha_y {
        ((c_q0[0] - c_p0[0]) * luma_gain).clamp(-0.045, 0.045)
    } else {
        0.0
    };

    let (dcb_step, dcr_step) = if jump_y < alpha_y * 1.45 {
        (
            (c_q0[1] - c_p0[1]) * chroma_gain,
            (c_q0[2] - c_p0[2]) * chroma_gain,
        )
    } else {
        (0.0, 0.0)
    };

    if dy_step == 0.0 && dcb_step == 0.0 && dcr_step == 0.0 {
        return;
    }

    buf.srgb[p0] = ycbcr_to_rgb(
        (c_p0[0] + dy_step).clamp(0.0, 1.0),
        c_p0[1] + dcb_step,
        c_p0[2] + dcr_step,
    );
    buf.srgb[q0] = ycbcr_to_rgb(
        (c_q0[0] - dy_step).clamp(0.0, 1.0),
        c_q0[1] - dcb_step,
        c_q0[2] - dcr_step,
    );

    if dp < beta_y * 0.5 && dq < beta_y * 0.5 && dy_step != 0.0 {
        let outer = dy_step * 0.35;
        buf.srgb[p1] = ycbcr_to_rgb((c_p1[0] + outer).clamp(0.0, 1.0), c_p1[1], c_p1[2]);
        buf.srgb[q1] = ycbcr_to_rgb((c_q1[0] - outer).clamp(0.0, 1.0), c_q1[1], c_q1[2]);
    }
}
