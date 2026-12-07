//! Profile classification and Vector Magic-style auto-parameter derivation.

use crate::alpha::{AlphaMap, AlphaState};
use crate::analyze::{ArtworkProfile, AutoTuning, ImageDiagnostics};
use crate::profile::SpatialTelemetry;

pub(crate) fn has_native_pixel_art_grid(
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    width: usize,
    height: usize,
) -> bool {
    if width < 8
        || height < 8
        || width > 128
        || height > 128
        || rgb_bytes.len() != width * height * 3
    {
        return false;
    }
    let px = |x: usize, y: usize| -> [u8; 3] {
        let b = (y * width + x) * 3;
        [rgb_bytes[b], rgb_bytes[b + 1], rgb_bytes[b + 2]]
    };
    let mut opaque = 0_usize;
    let mut pixel_art_dots = 0_usize;
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let i = y * width + x;
            if alpha.states[i] != AlphaState::Opaque {
                continue;
            }
            opaque += 1;
            let c = px(x, y);
            let (l, r, u, d) = (px(x - 1, y), px(x + 1, y), px(x, y - 1), px(x, y + 1));
            let is_mid = |a: [u8; 3], b: [u8; 3]| -> bool {
                a != b
                    && c != a
                    && c != b
                    && (0..3).all(|k| c[k] >= a[k].min(b[k]) && c[k] <= a[k].max(b[k]))
            };
            if is_mid(l, r) || is_mid(u, d) {
                return false;
            }
            if c != l && c != r && c != u && c != d {
                pixel_art_dots += 1;
            }
        }
    }
    opaque > 0 && pixel_art_dots * 100 >= opaque * 2
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_profile(
    palette_len: usize,
    flat_fraction: f32,
    transition_fraction: f32,
    thin_stroke_density: f32,
    jpeg_noise_score: f32,
    upscale_factor: Option<usize>,
    native_pixel_art: bool,
    spatial: SpatialTelemetry,
) -> ArtworkProfile {
    if (upscale_factor.is_some() || (native_pixel_art && palette_len <= 16))
        && jpeg_noise_score < 0.00055
        && spatial.smooth_grad_fraction < 0.12
    {
        return ArtworkProfile::PixelArt;
    }
    if jpeg_noise_score >= 0.00055 {
        return ArtworkProfile::NoisyJpegLogo;
    }
    if (spatial.bg_uneven && flat_fraction < 0.88 && thin_stroke_density > 0.002)
        || thin_stroke_density > 0.15
    {
        return ArtworkProfile::LineArtSketch;
    }
    if spatial.smooth_grad_fraction >= 0.12
        && (flat_fraction < 0.45 || palette_len > 12 || thin_stroke_density <= 0.002)
    {
        return ArtworkProfile::GradientArtwork;
    }
    if flat_fraction >= 0.58 || (palette_len <= 10 && flat_fraction >= 0.45) {
        return ArtworkProfile::CrispLogoText;
    }
    if palette_len > 24 && flat_fraction < 0.25 && spatial.color_entropy >= 0.55 {
        return ArtworkProfile::PhotoVector;
    }
    let _ = transition_fraction;
    ArtworkProfile::DetailedIllustration
}

/// Maps image telemetry deterministically to Vector Magic-style downstream parameters.
pub fn derive_auto_tuning(diag: &ImageDiagnostics) -> AutoTuning {
    let small_canvas = diag.width.min(diag.height) < 512;
    let fine_text = diag.thin_stroke_density > 0.015
        || (diag.thin_stroke_density > 0.004
            && diag.thin_stroke_density / diag.transition_fraction.max(0.05) > 0.032);

    let (epsilon, error_threshold, corner_threshold, precision) = match diag.profile {
        ArtworkProfile::PixelArt => (0.25, 0.35, 85.0, if small_canvas { 3 } else { 2 }),
        ArtworkProfile::CrispLogoText => {
            if diag.transition_fraction <= 0.025
                && diag.flat_fraction >= 0.90
                && diag.estimated_colors <= 8
            {
                (0.35, 0.50, 95.0, if small_canvas { 3 } else { 2 })
            } else {
                let eps = if fine_text || small_canvas {
                    0.52
                } else {
                    0.65
                };
                let err = if fine_text || small_canvas {
                    0.60
                } else {
                    0.72
                };
                let corner = if fine_text { 98.0 } else { 105.0 };
                let prec = if small_canvas || fine_text { 3 } else { 2 };
                (eps, err, corner, prec)
            }
        }
        ArtworkProfile::NoisyJpegLogo => {
            if fine_text || small_canvas {
                (0.68, 0.68, 100.0, if small_canvas { 3 } else { 2 })
            } else {
                (0.88, 0.88, 108.0, 2)
            }
        }
        ArtworkProfile::LineArtSketch => (0.55, 0.65, 100.0, 2),
        ArtworkProfile::GradientArtwork => (0.35, 0.45, 112.0, 2),
        ArtworkProfile::DetailedIllustration => (
            if diag.estimated_colors > 16 {
                1.05
            } else {
                0.90
            },
            if diag.estimated_colors > 16 {
                1.10
            } else {
                0.90
            },
            122.0,
            2,
        ),
        ArtworkProfile::PhotoVector => (1.15, 1.20, 125.0, 2),
    };

    AutoTuning {
        colors: diag.estimated_colors,
        epsilon,
        error_threshold,
        corner_threshold,
        precision,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_diag(profile: ArtworkProfile) -> ImageDiagnostics {
        ImageDiagnostics {
            width: 512,
            height: 512,
            has_transparency: false,
            transparent_fraction: 0.0,
            flat_fraction: 0.75,
            transition_fraction: 0.25,
            thin_stroke_density: 0.01,
            jpeg_noise_score: 0.0,
            estimated_colors: 5,
            pixel_upscale_factor: 1,
            gradient_coherence: 0.0,
            profile,
            estimated_qf: 1.0,
            adaptive_mvc_lambda: 0.25,
        }
    }

    #[test]
    fn crisp_small_text_logo_uses_tight_epsilon_and_high_precision() {
        let mut diag = base_diag(ArtworkProfile::CrispLogoText);
        diag.width = 240;
        diag.height = 80;
        diag.has_transparency = true;
        diag.transparent_fraction = 0.6;
        diag.thin_stroke_density = 0.04;
        diag.estimated_colors = 3;
        let tune = derive_auto_tuning(&diag);
        assert_eq!(tune.colors, 3);
        assert!(tune.epsilon <= 0.6);
        assert_eq!(tune.precision, 3);
    }

    #[test]
    fn noisy_jpeg_profile_uses_stronger_smoothing_budget() {
        let mut diag = base_diag(ArtworkProfile::NoisyJpegLogo);
        diag.width = 1024;
        diag.height = 1024;
        diag.thin_stroke_density = 0.005;
        diag.jpeg_noise_score = 0.0012;
        let tune = derive_auto_tuning(&diag);
        assert!(tune.epsilon >= 0.85);
        assert_eq!(tune.precision, 2);
    }

    #[test]
    fn noisy_jpeg_with_fine_text_tightens_epsilon_for_crisp_letters() {
        let mut diag = base_diag(ArtworkProfile::NoisyJpegLogo);
        diag.width = 571;
        diag.height = 1024;
        diag.thin_stroke_density = 0.025;
        diag.jpeg_noise_score = 0.0012;
        let tune = derive_auto_tuning(&diag);
        assert!(tune.epsilon <= 0.70);
        assert_eq!(tune.precision, 2);
    }
}
