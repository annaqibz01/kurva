//! Palette pruning eliminating phantom JPEG halos and collinear non-core AA gray entries.

use kurva_types::Oklab;

use crate::colorspace::{oklab_to_linear, WorkingBuffer};
use crate::quantize_kmeans::nearest_index;

/// Thresholds controlling halo candidate detection during palette pruning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaloPruneOptions {
    /// Maximum fraction of opaque pixels considered a tiny candidate entry.
    pub tiny_ratio: f64,
    /// Distance multiplier applied to `merge_de` when checking proximity to dominant colors.
    pub close_multiplier: f32,
    /// Whether to prune entries lying collinearly between two dominant colors in Oklab.
    pub check_collinear: bool,
}

impl HaloPruneOptions {
    /// Aggressive pruning profile for crisp `Logo` and `LogoAa` assets.
    pub const LOGO: Self = Self {
        tiny_ratio: 0.006,
        close_multiplier: 2.8,
        check_collinear: true,
    };

    /// Relaxed pruning profile for `ColorMode::Photo` preserving small features and transitions.
    pub const PHOTO: Self = Self {
        tiny_ratio: 0.001,
        close_multiplier: 1.4,
        check_collinear: false,
    };
}

/// Remove tiny palette colors (`< 0.6%` of opaque pixels) that lie close to a dominant color
/// or collinearly between two dominant colors (typical JPEG edge ringing / chroma halos).
pub fn prune_halo_entries(buf: &WorkingBuffer, palette: &mut Vec<Oklab>, merge_de: f32) {
    if palette.len() <= 2 {
        return;
    }
    let mut counts = vec![0usize; palette.len()];
    let mut total_opaque = 0usize;
    for i in 0..buf.len() {
        if buf.alpha[i] == 0 {
            continue;
        }
        counts[nearest_index(buf.pixel_oklab(i), palette)] += 1;
        total_opaque += 1;
    }
    if total_opaque == 0 {
        return;
    }
    let tiny_cap = (total_opaque as f64 * HaloPruneOptions::LOGO.tiny_ratio).max(6.0) as usize;
    let dominant_min = (total_opaque as f64 * 0.02).max(16.0) as usize;
    let close_dist = merge_de * HaloPruneOptions::LOGO.close_multiplier;
    let close_sq = close_dist * close_dist;
    let mut keep = vec![true; palette.len()];

    for i in 0..palette.len() {
        if counts[i] >= tiny_cap {
            continue;
        }
        let c = palette[i];
        if is_halo_candidate(i, c, palette, &counts, &keep, dominant_min, close_sq, true) {
            keep[i] = false;
        }
    }

    retain_kept(palette, &keep);
}

/// Remove any palette entry whose **pure interior core area** is tiny (`< 0.25%` of core pixels)
/// AND that lies strictly collinear in Linear sRGB between two larger dominant palette entries.
///
/// Solid gray shapes in real 3-color logos occupy a substantial interior core and are preserved;
/// phantom anti-aliasing gray entries (e.g. between pure black and white) collapse cleanly.
pub fn prune_collinear_non_core_entries(
    buf: &WorkingBuffer,
    core_mask: &[bool],
    palette: &mut Vec<Oklab>,
    max_linear_off_line: f32,
) {
    if palette.len() <= 2 || core_mask.len() != buf.len() {
        return;
    }
    let mut core_counts = vec![0usize; palette.len()];
    let mut total_core = 0usize;
    for (i, &is_core) in core_mask.iter().enumerate() {
        if !is_core || buf.alpha[i] == 0 {
            continue;
        }
        core_counts[nearest_index(buf.pixel_oklab(i), palette)] += 1;
        total_core += 1;
    }
    if total_core == 0 {
        return;
    }

    let tiny_core_cap = (total_core as f64 * 0.0025).max(4.0) as usize;
    let dominant_core_min = (total_core as f64 * 0.02).max(12.0) as usize;
    let pal_lin: Vec<[f32; 3]> = palette.iter().map(|&c| oklab_to_linear(c)).collect();
    let mut keep = vec![true; palette.len()];

    for i in 0..palette.len() {
        if core_counts[i] >= tiny_core_cap {
            continue;
        }
        let p = pal_lin[i];
        let mut is_aa_mid = false;
        for j in 0..palette.len() {
            if !keep[j] || j == i || core_counts[j] < dominant_core_min {
                continue;
            }
            for k in (j + 1)..palette.len() {
                if !keep[k] || k == i || core_counts[k] < dominant_core_min {
                    continue;
                }
                if is_collinear_linear(p, pal_lin[j], pal_lin[k], max_linear_off_line) {
                    is_aa_mid = true;
                    break;
                }
            }
            if is_aa_mid {
                break;
            }
        }
        if is_aa_mid {
            keep[i] = false;
        }
    }

    retain_kept(palette, &keep);
}

/// Remove tiny palette colors (`< 0.6%` of opaque weight) directly from histogram bins.
pub fn prune_halo_entries_from_bins(
    all_bins: &[crate::histogram_srgb::WeightedOklabBin],
    palette: &mut Vec<Oklab>,
    merge_de: f32,
) {
    prune_halo_entries_from_bins_with_opts(all_bins, palette, merge_de, HaloPruneOptions::LOGO);
}

/// Remove tiny palette colors from histogram bins using explicit [`HaloPruneOptions`].
pub fn prune_halo_entries_from_bins_with_opts(
    all_bins: &[crate::histogram_srgb::WeightedOklabBin],
    palette: &mut Vec<Oklab>,
    merge_de: f32,
    opts: HaloPruneOptions,
) {
    if palette.len() <= 2 {
        return;
    }
    let mut counts = vec![0usize; palette.len()];
    let mut total_opaque = 0usize;
    for b in all_bins {
        counts[nearest_index(b.lab, palette)] += b.count as usize;
        total_opaque += b.count as usize;
    }
    if total_opaque == 0 {
        return;
    }
    let tiny_cap = (total_opaque as f64 * opts.tiny_ratio).max(6.0) as usize;
    let dominant_min = (total_opaque as f64 * 0.02).max(16.0) as usize;
    let close_dist = merge_de * opts.close_multiplier;
    let close_sq = close_dist * close_dist;
    let mut keep = vec![true; palette.len()];

    for i in 0..palette.len() {
        if counts[i] >= tiny_cap {
            continue;
        }
        let c = palette[i];
        if is_halo_candidate(
            i,
            c,
            palette,
            &counts,
            &keep,
            dominant_min,
            close_sq,
            opts.check_collinear,
        ) {
            keep[i] = false;
        }
    }

    retain_kept(palette, &keep);
}

/// Remove collinear non-core entries directly from core histogram bins.
pub fn prune_collinear_non_core_entries_from_bins(
    core_bins: &[crate::histogram_srgb::WeightedOklabBin],
    palette: &mut Vec<Oklab>,
    max_linear_off_line: f32,
) {
    if palette.len() <= 2 || core_bins.is_empty() {
        return;
    }
    let mut core_counts = vec![0usize; palette.len()];
    let mut total_core = 0usize;
    for b in core_bins {
        core_counts[nearest_index(b.lab, palette)] += b.count as usize;
        total_core += b.count as usize;
    }
    if total_core == 0 {
        return;
    }

    let tiny_core_cap = (total_core as f64 * 0.0025).max(4.0) as usize;
    let dominant_core_min = (total_core as f64 * 0.02).max(12.0) as usize;
    let pal_lin: Vec<[f32; 3]> = palette.iter().map(|&c| oklab_to_linear(c)).collect();
    let mut keep = vec![true; palette.len()];

    for i in 0..palette.len() {
        if core_counts[i] >= tiny_core_cap {
            continue;
        }
        let p = pal_lin[i];
        let mut is_aa_mid = false;
        for j in 0..palette.len() {
            if !keep[j] || j == i || core_counts[j] < dominant_core_min {
                continue;
            }
            for k in (j + 1)..palette.len() {
                if !keep[k] || k == i || core_counts[k] < dominant_core_min {
                    continue;
                }
                if is_collinear_linear(p, pal_lin[j], pal_lin[k], max_linear_off_line) {
                    is_aa_mid = true;
                    break;
                }
            }
            if is_aa_mid {
                break;
            }
        }
        if is_aa_mid {
            keep[i] = false;
        }
    }

    retain_kept(palette, &keep);
}

#[allow(clippy::too_many_arguments)]
fn is_halo_candidate(
    i: usize,
    c: Oklab,
    palette: &[Oklab],
    counts: &[usize],
    keep: &[bool],
    dominant_min: usize,
    close_sq: f32,
    check_collinear: bool,
) -> bool {
    for j in 0..palette.len() {
        if !keep[j] || j == i || counts[j] < dominant_min {
            continue;
        }
        if c.dist_sq(palette[j]) < close_sq {
            return true;
        }
        if !check_collinear {
            continue;
        }
        for k in (j + 1)..palette.len() {
            if !keep[k] || k == i || counts[k] < dominant_min {
                continue;
            }
            if is_collinear_oklab(c, palette[j], palette[k], 0.045) {
                return true;
            }
        }
    }
    false
}

fn retain_kept(palette: &mut Vec<Oklab>, keep: &[bool]) {
    let kept: Vec<Oklab> = palette
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| if keep[i] { Some(c) } else { None })
        .collect();
    if !kept.is_empty() {
        *palette = kept;
    }
}

#[inline]
fn is_collinear_oklab(p: Oklab, a: Oklab, b: Oklab, max_off_line: f32) -> bool {
    let ab = [b.l - a.l, b.a - a.a, b.b - a.b];
    let ap = [p.l - a.l, p.a - a.a, p.b - a.b];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if denom < 1e-6 {
        return false;
    }
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0);
    let rx = a.l + t * ab[0] - p.l;
    let ry = a.a + t * ab[1] - p.a;
    let rz = a.b + t * ab[2] - p.b;
    (rx * rx + ry * ry + rz * rz).sqrt() < max_off_line
}

#[inline]
fn is_collinear_linear(p: [f32; 3], a: [f32; 3], b: [f32; 3], max_off_line: f32) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if denom < 1e-6 {
        return false;
    }
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0);
    let rx = a[0] + t * ab[0] - p[0];
    let ry = a[1] + t * ab[1] - p[1];
    let rz = a[2] + t * ab[2] - p[2];
    (rx * rx + ry * ry + rz * rz).sqrt() < max_off_line
}
