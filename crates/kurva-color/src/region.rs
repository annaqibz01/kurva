//! Connected-component pure interior region extraction over `FlatInterior` pixels.

use std::collections::VecDeque;

use kurva_types::ColorRgb;

use crate::alpha::{AlphaMap, AlphaState};
use crate::gradient::{GradientMap, PixelKind};

/// A connected component of perceptually uniform, opaque `FlatInterior` pixels.
#[derive(Debug, Clone)]
pub struct PureRegion {
    #[allow(dead_code)]
    pub id: usize,
    pub pixel_count: usize,
    pub mean_lab: [f32; 3],
    #[allow(dead_code)]
    pub mean_rgb: ColorRgb,
    /// Normalized purity weight in `(0.0, 1.0]`, down-weighting high-gradient micro-plateaus.
    pub purity: f32,
    /// True if any pixel in this region lies on a protected thin stroke or micro-dot.
    pub has_stroke: bool,
}

/// Extracted pure regions across uniform image interiors.
pub struct RegionMap {
    pub regions: Vec<PureRegion>,
}

/// Tight Oklab perceptual distance squared tolerance for region growing.
const REGION_TOL_SQ: f32 = 0.035 * 0.035;

#[inline]
pub(crate) fn dist_sq_oklab(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// Performs deterministic 4-connected flood-fill strictly over opaque `FlatInterior` pixels.
///
/// `Transition` and `AlphaState::{Edge, Transparent}` pixels are masked out so blurry
/// anti-aliased edges or semi-transparent mattes never bridge or contaminate pure regions.
pub fn extract(
    lab: &[[f32; 3]],
    rgb_bytes: &[u8],
    grad_map: &GradientMap,
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> RegionMap {
    let total = width * height;
    let kinds = &grad_map.kinds;
    let mut visited = vec![0_u8; total];
    let mut regions = Vec::new();
    let mut queue = VecDeque::with_capacity(4096);

    for start in 0..total {
        if kinds[start] != PixelKind::FlatInterior
            || alpha.states[start] != AlphaState::Opaque
            || visited[start] != 0
        {
            continue;
        }

        let region_id = regions.len();
        let seed_lab = lab[start];
        visited[start] = 1;
        queue.push_back(start);

        let mut count = 0_usize;
        let mut sum_lab = [0.0_f64; 3];
        let mut sum_rgb = [0_u64; 3];
        let mut sum_grad = 0.0_f64;
        let mut has_stroke = false;

        while let Some(curr) = queue.pop_front() {
            count += 1;
            let c_lab = lab[curr];
            sum_lab[0] += f64::from(c_lab[0]);
            sum_lab[1] += f64::from(c_lab[1]);
            sum_lab[2] += f64::from(c_lab[2]);
            sum_grad += f64::from(grad_map.magnitudes[curr]);
            if grad_map.thin_strokes[curr] {
                has_stroke = true;
            }

            let base = curr * 3;
            sum_rgb[0] += u64::from(rgb_bytes[base]);
            sum_rgb[1] += u64::from(rgb_bytes[base + 1]);
            sum_rgb[2] += u64::from(rgb_bytes[base + 2]);

            let x = curr % width;
            let y = curr / width;
            if x > 0 && x + 1 < width && y > 0 && y + 1 < height {
                for n_opt in [curr - 1, curr + 1, curr - width, curr + width] {
                    if kinds[n_opt] == PixelKind::FlatInterior
                        && alpha.states[n_opt] == AlphaState::Opaque
                        && visited[n_opt] == 0
                        && dist_sq_oklab(lab[n_opt], seed_lab) <= REGION_TOL_SQ
                        && dist_sq_oklab(lab[n_opt], c_lab) <= REGION_TOL_SQ
                    {
                        visited[n_opt] = 1;
                        queue.push_back(n_opt);
                    }
                }
            } else {
                for n_opt in [
                    x.checked_sub(1).map(|nx| y * width + nx),
                    (x + 1 < width).then(|| y * width + x + 1),
                    y.checked_sub(1).map(|ny| ny * width + x),
                    (y + 1 < height).then(|| (y + 1) * width + x),
                ]
                .into_iter()
                .flatten()
                {
                    if kinds[n_opt] == PixelKind::FlatInterior
                        && alpha.states[n_opt] == AlphaState::Opaque
                        && visited[n_opt] == 0
                        && dist_sq_oklab(lab[n_opt], seed_lab) <= REGION_TOL_SQ
                        && dist_sq_oklab(lab[n_opt], c_lab) <= REGION_TOL_SQ
                    {
                        visited[n_opt] = 1;
                        queue.push_back(n_opt);
                    }
                }
            }
        }

        let inv = 1.0 / count as f64;
        let mean_grad = (sum_grad * inv) as f32;
        let purity = if has_stroke || count >= 6 {
            1.0
        } else {
            (1.0 / (1.0 + mean_grad * 14.0)).clamp(0.15, 1.0)
        };

        regions.push(PureRegion {
            id: region_id,
            pixel_count: count,
            mean_lab: [
                (sum_lab[0] * inv) as f32,
                (sum_lab[1] * inv) as f32,
                (sum_lab[2] * inv) as f32,
            ],
            mean_rgb: ColorRgb::new(
                (sum_rgb[0] / count as u64) as u8,
                (sum_rgb[1] / count as u64) as u8,
                (sum_rgb[2] / count as u64) as u8,
            ),
            purity,
            has_stroke,
        });
    }

    RegionMap { regions }
}
