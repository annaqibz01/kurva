//! Adaptive 3D sRGB histogram binning (`32^3` for Logo/LogoAa, `64^3` for Photo),
//! dual-condition pre-flattening, and on-demand Oklab conversion for surviving bins only.

use kurva_types::{ColorMode, Oklab};

use crate::colorspace::{rgb_u8_to_oklab, srgb_lut, WorkingBuffer};

/// Adaptive histogram grid resolution per channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistResolution {
    /// 5 bits/channel (`32^3 = 32,768` bins) for `Logo` and `LogoAa`.
    Bits5,
    /// 6 bits/channel (`64^3 = 262,144` bins) for `Photo`.
    Bits6,
}

impl HistResolution {
    /// Select adaptive resolution from the resolved [`ColorMode`].
    #[inline]
    pub fn for_mode(mode: ColorMode) -> Self {
        match mode {
            ColorMode::Photo => Self::Bits6,
            _ => Self::Bits5,
        }
    }

    #[inline]
    pub fn shift(self) -> u32 {
        match self {
            Self::Bits5 => 3,
            Self::Bits6 => 2,
        }
    }

    #[inline]
    pub fn side(self) -> usize {
        match self {
            Self::Bits5 => 32,
            Self::Bits6 => 64,
        }
    }

    #[inline]
    pub fn len(self) -> usize {
        let s = self.side();
        s * s * s
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        false
    }

    #[inline]
    pub fn key(self, rgb: [u8; 3]) -> usize {
        let sh = self.shift();
        let bits = 8 - sh;
        let r = (rgb[0] >> sh) as usize;
        let g = (rgb[1] >> sh) as usize;
        let b = (rgb[2] >> sh) as usize;
        (r << (bits * 2)) | (g << bits) | b
    }
}

/// Accumulated weighted centroid in straight 8-bit sRGB space.
#[derive(Debug, Clone, Copy, Default)]
pub struct SrgbHistBin {
    pub count: u64,
    pub weight: f64,
    pub sum_r: f64,
    pub sum_g: f64,
    pub sum_b: f64,
}

impl SrgbHistBin {
    #[inline]
    pub fn add(&mut self, rgb: [u8; 3], w: f64) {
        self.count += 1;
        self.weight += w;
        self.sum_r += rgb[0] as f64 * w;
        self.sum_g += rgb[1] as f64 * w;
        self.sum_b += rgb[2] as f64 * w;
    }

    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        self.count += other.count;
        self.weight += other.weight;
        self.sum_r += other.sum_r;
        self.sum_g += other.sum_g;
        self.sum_b += other.sum_b;
    }

    #[inline]
    pub fn mean_f32(&self) -> [f32; 3] {
        if self.weight <= 1e-12 {
            return [0.0, 0.0, 0.0];
        }
        let inv = 1.0 / self.weight;
        [
            (self.sum_r * inv) as f32,
            (self.sum_g * inv) as f32,
            (self.sum_b * inv) as f32,
        ]
    }

    #[inline]
    pub fn mean_u8(&self) -> [u8; 3] {
        let [r, g, b] = self.mean_f32();
        [
            r.clamp(0.0, 255.0).round() as u8,
            g.clamp(0.0, 255.0).round() as u8,
            b.clamp(0.0, 255.0).round() as u8,
        ]
    }
}

/// Surviving histogram bin promoted to dual-space representation (converted once from sRGB).
#[derive(Debug, Clone, Copy)]
pub struct WeightedOklabBin {
    pub lab: Oklab,
    pub srgb: [u8; 3],
    pub linear: [f32; 3],
    pub count: u64,
    pub weight: f64,
}

/// Canonical list of active `(bin_key, SrgbHistBin)` entries.
pub type HistBinList = Vec<(u32, SrgbHistBin)>;

/// Single-pass builder returning `(core_bins, all_opaque_bins)` in canonical key order.
pub fn build_srgb_histograms(
    buf: &WorkingBuffer,
    core_mask: &[bool],
    res: HistResolution,
) -> (HistBinList, HistBinList) {
    let n_slots = res.len();
    let mut core_grid = vec![SrgbHistBin::default(); n_slots];
    let mut all_grid = vec![SrgbHistBin::default(); n_slots];

    for i in 0..buf.len() {
        let a = buf.alpha[i];
        if a == 0 {
            continue;
        }
        let rgb = buf.srgb[i];
        let key = res.key(rgb);
        let w = (a as f64 / 255.0).max(0.25);
        all_grid[key].add(rgb, w);
        if core_mask[i] {
            core_grid[key].add(rgb, w);
        }
    }

    let core_bins = collect_active_bins(&core_grid);
    let all_bins = collect_active_bins(&all_grid);
    (core_bins, all_bins)
}

fn collect_active_bins(grid: &[SrgbHistBin]) -> Vec<(u32, SrgbHistBin)> {
    let mut out = Vec::new();
    for (k, bin) in grid.iter().enumerate() {
        if bin.weight > 0.0 {
            out.push((k as u32, *bin));
        }
    }
    out
}

/// Dual-condition adaptive pre-flattening in straight sRGB.
///
/// Merges minor bin `c` into the closest dominant peak `p` **only when both hold**:
/// 1. Euclidean sRGB distance `<= noise_floor_srgb`
/// 2. Relative weight `c.weight / p.weight < pop_ratio_cap`
///
/// Clean PNGs have `noise_floor_srgb` near `0..1.5`, preserving intentional dark accents such as
/// charcoal `(15, 15, 15)`. Compressed JPEGs absorb sparse ringing bins (e.g. `(17, 17, 17)`).
pub fn preflatten_histogram(
    bins: &mut Vec<(u32, SrgbHistBin)>,
    noise_floor_srgb: f32,
    pop_ratio_cap: f64,
) -> usize {
    if bins.len() <= 1 || noise_floor_srgb <= 0.5 || pop_ratio_cap <= 0.0 {
        return 0;
    }

    // Order canonically by descending weight, tie-broken by ascending key.
    bins.sort_by(|a, b| {
        b.1.weight
            .total_cmp(&a.1.weight)
            .then_with(|| a.0.cmp(&b.0))
    });

    let thresh_sq = noise_floor_srgb * noise_floor_srgb;
    let mut peaks: Vec<(u32, SrgbHistBin, [f32; 3])> = Vec::with_capacity(bins.len());
    let mut merged = 0usize;

    for (key, bin) in bins.drain(..) {
        let mean = bin.mean_f32();
        let mut target: Option<(usize, f32)> = None;

        for (p_idx, &(_, ref p_bin, p_mean)) in peaks.iter().enumerate() {
            if bin.weight >= p_bin.weight * pop_ratio_cap {
                continue;
            }
            let dr = mean[0] - p_mean[0];
            let dg = mean[1] - p_mean[1];
            let db = mean[2] - p_mean[2];
            let d2 = dr * dr + dg * dg + db * db;
            if d2 <= thresh_sq && target.is_none_or(|(_, best)| d2 < best) {
                target = Some((p_idx, d2));
            }
        }

        if let Some((p_idx, _)) = target {
            peaks[p_idx].1.merge_from(&bin);
            peaks[p_idx].2 = peaks[p_idx].1.mean_f32();
            merged += 1;
        } else {
            peaks.push((key, bin, mean));
        }
    }

    *bins = peaks.into_iter().map(|(k, b, _)| (k, b)).collect();
    bins.sort_by_key(|(k, _)| *k);
    merged
}

/// Convert surviving sRGB histogram bins to dual-space [`WeightedOklabBin`] entries once.
pub fn bins_to_oklab(bins: &[(u32, SrgbHistBin)]) -> Vec<WeightedOklabBin> {
    let lut = srgb_lut();
    let mut out = Vec::with_capacity(bins.len());
    for (_, bin) in bins {
        let srgb = bin.mean_u8();
        let lab = rgb_u8_to_oklab(srgb);
        if !lab.is_finite() {
            continue;
        }
        let linear = [
            lut[srgb[0] as usize],
            lut[srgb[1] as usize],
            lut[srgb[2] as usize],
        ];
        out.push(WeightedOklabBin {
            lab,
            srgb,
            linear,
            count: bin.count,
            weight: bin.weight,
        });
    }
    out
}
