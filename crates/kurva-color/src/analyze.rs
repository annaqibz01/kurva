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

use crate::analyze_tuning::classify_profile;
pub use crate::analyze_tuning::derive_auto_tuning;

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

    let native_pixel_art =
        crate::analyze_tuning::has_native_pixel_art_grid(rgb_bytes, alpha, width, height);
    let det_profile = classify_profile(
        palette_len,
        flat_fraction,
        transition_fraction,
        thin_stroke_density,
        jpeg_noise_score,
        upscale_factor,
        native_pixel_art,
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
