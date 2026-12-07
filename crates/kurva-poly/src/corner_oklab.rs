//! Local Oklab visual cue extractor (`grad_mag`, `edge_transition_width`, `structure_tensor_eig_ratio`).

use kurva_color::OklabSoaBuffer;
use kurva_types::Point2D;

#[inline]
pub(crate) fn sanitize(val: f64, lo: f32, hi: f32) -> f32 {
    if val.is_finite() {
        (val as f32).clamp(lo, hi)
    } else {
        0.0
    }
}

#[inline]
fn sample_oklab_bilinear(soa: &OklabSoaBuffer, x: f64, y: f64) -> [f64; 3] {
    let cx = x.clamp(0.5, (soa.width as f64 - 0.5).max(0.5));
    let cy = y.clamp(0.5, (soa.height as f64 - 0.5).max(0.5));
    let x0 = (cx - 0.5).floor().clamp(0.0, (soa.width - 1) as f64) as usize;
    let y0 = (cy - 0.5).floor().clamp(0.0, (soa.height - 1) as f64) as usize;
    let x1 = (x0 + 1).min(soa.width - 1);
    let y1 = (y0 + 1).min(soa.height - 1);
    let tx = (cx - 0.5 - x0 as f64).clamp(0.0, 1.0);
    let ty = (cy - 0.5 - y0 as f64).clamp(0.0, 1.0);
    let (i00, i10, i01, i11) = (
        y0 * soa.width + x0,
        y0 * soa.width + x1,
        y1 * soa.width + x0,
        y1 * soa.width + x1,
    );
    let (w00, w10, w01, w11) = (
        (1.0 - tx) * (1.0 - ty),
        tx * (1.0 - ty),
        (1.0 - tx) * ty,
        tx * ty,
    );
    [
        w00 * f64::from(soa.l[i00])
            + w10 * f64::from(soa.l[i10])
            + w01 * f64::from(soa.l[i01])
            + w11 * f64::from(soa.l[i11]),
        w00 * f64::from(soa.a[i00])
            + w10 * f64::from(soa.a[i10])
            + w01 * f64::from(soa.a[i01])
            + w11 * f64::from(soa.a[i11]),
        w00 * f64::from(soa.b[i00])
            + w10 * f64::from(soa.b[i10])
            + w01 * f64::from(soa.b[i01])
            + w11 * f64::from(soa.b[i11]),
    ]
}

pub(crate) fn extract_oklab_cues(p: Point2D<f64>, oklab: Option<&OklabSoaBuffer>) -> [f32; 3] {
    let Some(soa) = oklab else {
        return [0.0; 3];
    };
    if soa.width < 5 || soa.height < 5 || !p.x.is_finite() || !p.y.is_finite() {
        return [0.0; 3];
    }
    let ix = p.x.clamp(2.0, (soa.width - 3) as f64).floor() as usize;
    let iy = p.y.clamp(2.0, (soa.height - 3) as f64).floor() as usize;
    let (mut jxx, mut jyy, mut jxy) = (0.0f64, 0.0f64, 0.0f64);
    let (mut c_gx, mut c_gy, mut c_mag) = (0.0f64, 0.0f64, 0.0f64);
    for dy in -1..=1_isize {
        for dx in -1..=1_isize {
            let idx = (iy as isize + dy) as usize * soa.width + (ix as isize + dx) as usize;
            let gx = 0.5 * f64::from(soa.l[idx + 1] - soa.l[idx - 1]);
            let gy = 0.5 * f64::from(soa.l[idx + soa.width] - soa.l[idx - soa.width]);
            let gxa = 0.5 * f64::from(soa.a[idx + 1] - soa.a[idx - 1]);
            let gya = 0.5 * f64::from(soa.a[idx + soa.width] - soa.a[idx - soa.width]);
            let gxb = 0.5 * f64::from(soa.b[idx + 1] - soa.b[idx - 1]);
            let gyb = 0.5 * f64::from(soa.b[idx + soa.width] - soa.b[idx - soa.width]);
            jxx += gx * gx + gxa * gxa + gxb * gxb;
            jyy += gy * gy + gya * gya + gyb * gyb;
            jxy += gx * gy + gxa * gya + gxb * gyb;
            if dx == 0 && dy == 0 {
                c_gx = gx;
                c_gy = gy;
                c_mag = (gx * gx + gy * gy + gxa * gxa + gya * gya + gxb * gxb + gyb * gyb).sqrt();
            }
        }
    }
    let tr = jxx + jyy;
    let disc = ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt();
    let lam1 = 0.5 * (tr + disc);
    let lam2 = (0.5 * (tr - disc)).max(0.0);
    let eig_ratio = lam2 / (lam1 + 1.0e-6);

    let g_len = c_gx.hypot(c_gy);
    let (ux, uy) = if g_len > 1.0e-6 {
        (c_gx / g_len, c_gy / g_len)
    } else {
        (1.0, 0.0)
    };
    let c_lo = sample_oklab_bilinear(soa, p.x - 3.0 * ux, p.y - 3.0 * uy);
    let c_hi = sample_oklab_bilinear(soa, p.x + 3.0 * ux, p.y + 3.0 * uy);
    let dir = [c_hi[0] - c_lo[0], c_hi[1] - c_lo[1], c_hi[2] - c_lo[2]];
    let dir_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    let width_norm = if dir_sq > 1.0e-5 {
        let (mut t10, mut t90) = (None, None);
        for step in 0..=12 {
            let t = -3.0 + 0.5 * step as f64;
            let s = sample_oklab_bilinear(soa, p.x + t * ux, p.y + t * uy);
            let proj =
                ((s[0] - c_lo[0]) * dir[0] + (s[1] - c_lo[1]) * dir[1] + (s[2] - c_lo[2]) * dir[2])
                    / dir_sq;
            if t10.is_none() && proj >= 0.10 {
                t10 = Some(t);
            }
            if proj <= 0.90 {
                t90 = Some(t);
            }
        }
        match (t10, t90) {
            (Some(a), Some(b)) => ((b - a).abs() / 6.0).clamp(0.0, 1.0),
            _ => 0.0,
        }
    } else {
        0.0
    };
    [
        sanitize(c_mag / 0.5, 0.0, 1.0),
        sanitize(width_norm, 0.0, 1.0),
        sanitize(eig_ratio, 0.0, 1.0),
    ]
}
