//! H.264/HEVC-style directional adaptive 8x8 loop deblocking in Oklab.

use kurva_types::Oklab;

use crate::colorspace::WorkingBuffer;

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

    let alpha_l = (0.048 + 0.036 * strength).clamp(0.03, 0.14);
    let beta_l = (0.018 + 0.016 * strength).clamp(0.012, 0.065);
    let chroma_gain = (0.36 * strength).clamp(0.10, 0.50);
    let luma_gain = (0.18 * strength).clamp(0.05, 0.28);

    // Vertical block seams (x = 8, 16, 24, ...).
    for y in 0..h {
        let row = y * w;
        let mut x = 8usize;
        while x + 1 < w {
            let p1 = row + x - 2;
            let p0 = row + x - 1;
            let q0 = row + x;
            let q1 = row + x + 1;
            filter_seam_4(
                buf,
                stroke_mask,
                [p1, p0, q0, q1],
                alpha_l,
                beta_l,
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
                alpha_l,
                beta_l,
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
    alpha_l: f32,
    beta_l: f32,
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

    let c_p1 = buf.oklab[p1];
    let c_p0 = buf.oklab[p0];
    let c_q0 = buf.oklab[q0];
    let c_q1 = buf.oklab[q1];

    let dp = (c_p1.l - c_p0.l).abs();
    let dq = (c_q1.l - c_q0.l).abs();
    let jump_l = (c_q0.l - c_p0.l).abs();

    // Only filter luma when the seam jump looks like block quantization rather than a true edge.
    let dl_step = if dp < beta_l && dq < beta_l && jump_l < alpha_l {
        ((c_q0.l - c_p0.l) * luma_gain).clamp(-0.04, 0.04)
    } else {
        0.0
    };

    // Chroma is more tolerant of smoothing when luminance agrees across the seam.
    let (da_step, db_step) = if jump_l < alpha_l * 1.45 {
        (
            (c_q0.a - c_p0.a) * chroma_gain,
            (c_q0.b - c_p0.b) * chroma_gain,
        )
    } else {
        (0.0, 0.0)
    };

    if dl_step == 0.0 && da_step == 0.0 && db_step == 0.0 {
        return;
    }

    buf.oklab[p0] = Oklab::new(
        (c_p0.l + dl_step).clamp(0.0, 1.0),
        c_p0.a + da_step,
        c_p0.b + db_step,
    );
    buf.oklab[q0] = Oklab::new(
        (c_q0.l - dl_step).clamp(0.0, 1.0),
        c_q0.a - da_step,
        c_q0.b - db_step,
    );

    // Light outer-tap propagation for very flat blocks (H.264 strong filter analog).
    if dp < beta_l * 0.5 && dq < beta_l * 0.5 && dl_step != 0.0 {
        let outer = dl_step * 0.35;
        buf.oklab[p1] = Oklab::new((c_p1.l + outer).clamp(0.0, 1.0), c_p1.a, c_p1.b);
        buf.oklab[q1] = Oklab::new((c_q1.l - outer).clamp(0.0, 1.0), c_q1.a, c_q1.b);
    }
}
