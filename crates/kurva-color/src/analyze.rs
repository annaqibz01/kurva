//! Deterministic image diagnostics and 7-profile Vector Magic-style auto-parameter derivation.

use crate::alpha::{AlphaMap, AlphaState};
use crate::gradient::{GradientMap, PixelKind};
use crate::profile::{is_shaded_monochrome_emblem, SpatialTelemetry};

/// High-level visual classification inferred from image telemetry across 7 scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtworkProfile {
    /// Flat-fill logos, icons, and sharp typography with crisp or AA borders.
    CrispLogoText,
    /// Logo or graphic exhibiting 8x8 DCT blocking or ringing artifacts.
    NoisyJpegLogo,
    /// Native or integer-upscaled pixel art with discrete palette and near-zero AA.
    PixelArt,
    /// Dominant 2-tone or uneven illumination scan with thin strokes/sketches.
    LineArtSketch,
    /// Coherent directional spatial color gradients with low 2nd-order curvature.
    GradientArtwork,
    /// Multi-tone or cel-shaded illustration with denser color transitions.
    DetailedIllustration,
    /// High-entropy photographic or richly textured raster without flat blocks.
    PhotoVector,
}

impl ArtworkProfile {
    /// Short lowercase identifier for CLI telemetry logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::CrispLogoText => "crisp-logo-text",
            Self::NoisyJpegLogo => "noisy-jpeg-logo",
            Self::PixelArt => "pixel-art",
            Self::LineArtSketch => "line-art-sketch",
            Self::GradientArtwork => "gradient-artwork",
            Self::DetailedIllustration => "detailed-illustration",
            Self::PhotoVector => "photo-vector",
        }
    }
}

/// Telemetry collected deterministically during color preprocessing and quantization.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageDiagnostics {
    pub width: usize,
    pub height: usize,
    pub has_transparency: bool,
    pub transparent_fraction: f32,
    pub flat_fraction: f32,
    pub transition_fraction: f32,
    pub thin_stroke_density: f32,
    pub jpeg_noise_score: f32,
    pub estimated_colors: usize,
    pub pixel_upscale_factor: usize,
    pub gradient_coherence: f32,
    pub profile: ArtworkProfile,
    pub estimated_qf: f32,
    pub adaptive_mvc_lambda: f32,
}

/// Vectorization parameters automatically tuned from [`ImageDiagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTuning {
    pub colors: usize,
    pub epsilon: f64,
    pub error_threshold: f64,
    pub corner_threshold: f64,
    pub precision: u32,
}

/// Computes [`ImageDiagnostics`] and derives [`AutoTuning`] from the analyzed raster.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_and_tune(
    rgb_bytes: &[u8],
    alpha: &AlphaMap,
    grad_map: &GradientMap,
    spatial: SpatialTelemetry,
    upscale_factor: Option<usize>,
    jpeg_noise_score: f32,
    palette_len: usize,
    width: usize,
    height: usize,
) -> (ImageDiagnostics, AutoTuning) {
    let total = (width * height).max(1);
    let opaque_total = total.saturating_sub(alpha.transparent_count).max(1);
    let (mut flat_opaque, mut transition_opaque) = (0_usize, 0_usize);
    for (&state, &kind) in alpha.states.iter().zip(grad_map.kinds.iter()) {
        if state == AlphaState::Transparent {
            continue;
        }
        match kind {
            PixelKind::FlatInterior => flat_opaque += 1,
            PixelKind::Transition => transition_opaque += 1,
        }
    }

    let transparent_fraction = alpha.transparent_count as f32 / total as f32;
    let flat_fraction = flat_opaque as f32 / opaque_total as f32;
    let transition_fraction = transition_opaque as f32 / opaque_total as f32;
    let thin_stroke_density = grad_map.thin_stroke_count as f32 / opaque_total as f32;

    let det_profile = classify_profile(
        width,
        height,
        palette_len,
        flat_fraction,
        transition_fraction,
        thin_stroke_density,
        jpeg_noise_score,
        upscale_factor,
        spatial,
    );
    let profile_inf =
        crate::tiny_mlp_profile::infer_profile_full(rgb_bytes, Some(&alpha.alphas), width, height);
    let profile = if matches!(
        det_profile,
        ArtworkProfile::GradientArtwork
            | ArtworkProfile::PhotoVector
            | ArtworkProfile::DetailedIllustration
    ) && is_shaded_monochrome_emblem(rgb_bytes, alpha, width, height)
    {
        ArtworkProfile::CrispLogoText
    } else if matches!(
        det_profile,
        ArtworkProfile::CrispLogoText | ArtworkProfile::NoisyJpegLogo
    ) {
        match profile_inf.best_class {
            Some(crate::tiny_mlp_profile::ProfileClass::FlatVector)
                if profile_inf.estimated_qf < 0.78 && jpeg_noise_score >= 0.00020 =>
            {
                ArtworkProfile::NoisyJpegLogo
            }
            Some(
                crate::tiny_mlp_profile::ProfileClass::FlatVector
                | crate::tiny_mlp_profile::ProfileClass::TypographyMicro,
            ) => ArtworkProfile::CrispLogoText,
            _ => det_profile,
        }
    } else {
        det_profile
    };

    let adaptive_mvc_lambda = match profile {
        ArtworkProfile::LineArtSketch => profile_inf.adaptive_mvc_lambda.max(1.25),
        ArtworkProfile::NoisyJpegLogo => profile_inf.adaptive_mvc_lambda.max(1.0),
        ArtworkProfile::CrispLogoText => profile_inf.adaptive_mvc_lambda.min(0.35),
        _ => profile_inf.adaptive_mvc_lambda,
    };

    let diagnostics = ImageDiagnostics {
        width,
        height,
        has_transparency: alpha.has_transparency,
        transparent_fraction,
        flat_fraction,
        transition_fraction,
        thin_stroke_density,
        jpeg_noise_score,
        estimated_colors: palette_len.max(1),
        pixel_upscale_factor: if profile == ArtworkProfile::PixelArt {
            upscale_factor.unwrap_or(1)
        } else {
            1
        },
        gradient_coherence: spatial.smooth_grad_fraction,
        profile,
        estimated_qf: profile_inf.estimated_qf,
        adaptive_mvc_lambda,
    };
    let tuning = derive_auto_tuning(&diagnostics);
    (diagnostics, tuning)
}

#[allow(clippy::too_many_arguments)]
fn classify_profile(
    width: usize,
    height: usize,
    palette_len: usize,
    flat_fraction: f32,
    transition_fraction: f32,
    thin_stroke_density: f32,
    jpeg_noise_score: f32,
    upscale_factor: Option<usize>,
    spatial: SpatialTelemetry,
) -> ArtworkProfile {
    if upscale_factor.is_some() && jpeg_noise_score < 0.00055 && spatial.smooth_grad_fraction < 0.12
    {
        return ArtworkProfile::PixelArt;
    }
    if jpeg_noise_score >= 0.00055 {
        return ArtworkProfile::NoisyJpegLogo;
    }
    if width <= 192
        && height <= 192
        && transition_fraction <= 0.025
        && flat_fraction >= 0.88
        && palette_len <= 16
    {
        return ArtworkProfile::PixelArt;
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
