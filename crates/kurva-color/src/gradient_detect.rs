//! Smooth linear gradient candidate detection in Oklab per connected region.

use kurva_types::{GradientCandidate, Oklab};

use crate::colorspace::{oklab_to_srgb, WorkingBuffer};
use crate::island_cleanup::{extract_components, RegionComponent};

const MIN_GRADIENT_PIXELS: usize = 64;
const MIN_GRADIENT_SPAN_DE: f64 = 0.06;
const MIN_GRADIENT_R2: f64 = 0.80;

/// Detect connected regions whose original Oklab colors fit a smooth linear ramp.
pub fn detect_gradient_candidates(buf: &WorkingBuffer, indices: &[u8]) -> Vec<GradientCandidate> {
    let regions = extract_components(buf.width, buf.height, indices);
    detect_gradient_candidates_from_regions(buf, &regions)
}

/// Detect smooth linear gradients reusing previously extracted connected regions.
pub fn detect_gradient_candidates_from_regions(
    buf: &WorkingBuffer,
    regions: &[RegionComponent],
) -> Vec<GradientCandidate> {
    let mut candidates = Vec::new();
    for comp in regions {
        if comp.pixels.len() < MIN_GRADIENT_PIXELS {
            continue;
        }
        if let Some(cand) = fit_region_gradient(buf, comp) {
            candidates.push(cand);
        }
    }
    candidates
}

fn fit_region_gradient(buf: &WorkingBuffer, comp: &RegionComponent) -> Option<GradientCandidate> {
    let w = buf.width as f64;
    let stride = (comp.pixels.len() / 4096).max(1);

    // Fast sRGB range rejection: skip huge flat solid regions before calling Oklab cbrt.
    let mut min_r = 255u8;
    let mut max_r = 0u8;
    let mut min_g = 255u8;
    let mut max_g = 0u8;
    let mut min_b = 255u8;
    let mut max_b = 0u8;
    for &p in comp.pixels.iter().step_by(stride) {
        let [r, g, b] = buf.srgb[p];
        min_r = min_r.min(r);
        max_r = max_r.max(r);
        min_g = min_g.min(g);
        max_g = max_g.max(g);
        min_b = min_b.min(b);
        max_b = max_b.max(b);
    }
    if (max_r - min_r).max(max_g - min_g).max(max_b - min_b) < 12 {
        return None;
    }

    let mut samples: Vec<(f64, f64, Oklab)> =
        Vec::with_capacity(comp.pixels.len().div_ceil(stride));
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    let mut ml = 0.0f64;
    let mut ma = 0.0f64;
    let mut mb = 0.0f64;

    for &p in comp.pixels.iter().step_by(stride) {
        let x = (p as f64 % w).floor();
        let y = (p as f64 / w).floor();
        let c = buf.pixel_oklab(p);
        mx += x;
        my += y;
        ml += c.l as f64;
        ma += c.a as f64;
        mb += c.b as f64;
        samples.push((x, y, c));
    }

    let n = samples.len() as f64;
    if n < MIN_GRADIENT_PIXELS as f64 {
        return None;
    }
    mx /= n;
    my /= n;
    ml /= n;
    ma /= n;
    mb /= n;

    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sxl, mut syl) = (0.0f64, 0.0f64);
    let (mut sxa, mut sya) = (0.0f64, 0.0f64);
    let (mut sxb, mut syb) = (0.0f64, 0.0f64);
    let mut total_var = 0.0f64;

    for &(x, y, c) in &samples {
        let dx = x - mx;
        let dy = y - my;
        let dl = c.l as f64 - ml;
        let da = c.a as f64 - ma;
        let db = c.b as f64 - mb;

        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
        sxl += dx * dl;
        syl += dy * dl;
        sxa += dx * da;
        sya += dy * da;
        sxb += dx * db;
        syb += dy * db;
        total_var += dl * dl + da * da + db * db;
    }

    if total_var < 1e-5 {
        return None;
    }

    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-6 {
        return None;
    }

    let gl = solve_2x2(sxx, sxy, syy, det, sxl, syl);
    let ga = solve_2x2(sxx, sxy, syy, det, sxa, sya);
    let gb = solve_2x2(sxx, sxy, syy, det, sxb, syb);

    let mut rss = 0.0f64;
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;

    let dir_x_raw = gl.0 + ga.0 * 0.5 + gb.0 * 0.5;
    let dir_y_raw = gl.1 + ga.1 * 0.5 + gb.1 * 0.5;
    let dir_norm = (dir_x_raw * dir_x_raw + dir_y_raw * dir_y_raw).sqrt();
    if dir_norm < 1e-6 {
        return None;
    }
    let dir_x = dir_x_raw / dir_norm;
    let dir_y = dir_y_raw / dir_norm;

    for &(x, y, c) in &samples {
        let dx = x - mx;
        let dy = y - my;
        let pl = ml + gl.0 * dx + gl.1 * dy;
        let pa = ma + ga.0 * dx + ga.1 * dy;
        let pb = mb + gb.0 * dx + gb.1 * dy;
        let el = c.l as f64 - pl;
        let ea = c.a as f64 - pa;
        let eb = c.b as f64 - pb;
        rss += el * el + ea * ea + eb * eb;

        let t = dx * dir_x + dy * dir_y;
        min_t = min_t.min(t);
        max_t = max_t.max(t);
    }

    let r_squared = (1.0 - rss / total_var).clamp(0.0, 1.0);
    if !r_squared.is_finite() || r_squared < MIN_GRADIENT_R2 {
        return None;
    }

    let start_lab = Oklab::new(
        (ml + (gl.0 * dir_x + gl.1 * dir_y) * min_t) as f32,
        (ma + (ga.0 * dir_x + ga.1 * dir_y) * min_t) as f32,
        (mb + (gb.0 * dir_x + gb.1 * dir_y) * min_t) as f32,
    );
    let end_lab = Oklab::new(
        (ml + (gl.0 * dir_x + gl.1 * dir_y) * max_t) as f32,
        (ma + (ga.0 * dir_x + ga.1 * dir_y) * max_t) as f32,
        (mb + (gb.0 * dir_x + gb.1 * dir_y) * max_t) as f32,
    );

    let span = start_lab.dist(end_lab) as f64;
    if !span.is_finite() || span < MIN_GRADIENT_SPAN_DE {
        return None;
    }

    Some(GradientCandidate {
        region_id: comp.id,
        palette_index: comp.label,
        bbox: comp.bbox,
        dir_x: dir_x as f32,
        dir_y: dir_y as f32,
        start_rgb: oklab_to_srgb(start_lab),
        end_rgb: oklab_to_srgb(end_lab),
        r_squared: r_squared as f32,
    })
}

#[inline]
fn solve_2x2(sxx: f64, sxy: f64, syy: f64, det: f64, rhs_x: f64, rhs_y: f64) -> (f64, f64) {
    (
        (syy * rhs_x - sxy * rhs_y) / det,
        (sxx * rhs_y - sxy * rhs_x) / det,
    )
}
