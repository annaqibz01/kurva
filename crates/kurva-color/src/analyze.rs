//! Deterministic image diagnostics and Vector Magic-style auto-parameter derivation.

use crate::alpha::{AlphaMap, AlphaState};
use crate::gradient::{GradientMap, PixelKind};

/// High-level visual classification inferred from image telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtworkProfile {
    /// Flat-fill logos, icons, and sharp typography with crisp or AA borders.
    CrispLogoText,
    /// Logo or graphic exhibiting 8x8 DCT blocking or ringing artifacts.
    NoisyJpegLogo,
    /// Multi-tone or cel-shaded illustration with denser color transitions.
    DetailedIllustration,
    /// Alias-free pixel-sharp art or binary raster with near-zero transition bands.
    PixelSharp,
}

impl ArtworkProfile {
    /// Short lowercase identifier for CLI telemetry logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::CrispLogoText => "crisp-logo-text",
            Self::NoisyJpegLogo => "noisy-jpeg-logo",
            Self::DetailedIllustration => "detailed-illustration",
            Self::PixelSharp => "pixel-sharp",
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
    pub profile: ArtworkProfile,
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
pub fn analyze_and_tune(
    alpha: &AlphaMap,
    grad_map: &GradientMap,
    jpeg_noise_score: f32,
    palette_len: usize,
    width: usize,
    height: usize,
) -> (ImageDiagnostics, AutoTuning) {
    let total = (width * height).max(1);
    let opaque_total = total.saturating_sub(alpha.transparent_count).max(1);

    let mut flat_opaque = 0_usize;
    let mut transition_opaque = 0_usize;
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

    let profile = if jpeg_noise_score >= 0.00055 {
        ArtworkProfile::NoisyJpegLogo
    } else if transition_fraction <= 0.025 && flat_fraction >= 0.90 && palette_len <= 8 {
        ArtworkProfile::PixelSharp
    } else if flat_fraction >= 0.58 || (palette_len <= 10 && flat_fraction >= 0.45) {
        ArtworkProfile::CrispLogoText
    } else {
        ArtworkProfile::DetailedIllustration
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
        profile,
    };

    let tuning = derive_auto_tuning(&diagnostics);
    (diagnostics, tuning)
}

/// Maps image telemetry deterministically to Vector Magic-style downstream parameters.
pub fn derive_auto_tuning(diag: &ImageDiagnostics) -> AutoTuning {
    let min_dim = diag.width.min(diag.height);
    let small_canvas = min_dim < 512;
    let fine_text = diag.thin_stroke_density > 0.015
        || (diag.thin_stroke_density > 0.004
            && diag.thin_stroke_density / diag.transition_fraction.max(0.05) > 0.032);

    let (epsilon, error_threshold, corner_threshold, precision) = match diag.profile {
        ArtworkProfile::PixelSharp => (0.35, 0.50, 95.0, if small_canvas { 3 } else { 2 }),
        ArtworkProfile::CrispLogoText => {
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
        ArtworkProfile::NoisyJpegLogo => {
            if fine_text || small_canvas {
                (0.68, 0.68, 100.0, if small_canvas { 3 } else { 2 })
            } else {
                (0.88, 0.88, 108.0, 2)
            }
        }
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

    #[test]
    fn crisp_small_text_logo_uses_tight_epsilon_and_high_precision() {
        let diag = ImageDiagnostics {
            width: 240,
            height: 80,
            has_transparency: true,
            transparent_fraction: 0.6,
            flat_fraction: 0.78,
            transition_fraction: 0.22,
            thin_stroke_density: 0.04,
            jpeg_noise_score: 0.0,
            estimated_colors: 3,
            profile: ArtworkProfile::CrispLogoText,
        };
        let tune = derive_auto_tuning(&diag);
        assert_eq!(tune.colors, 3);
        assert!(tune.epsilon <= 0.6);
        assert_eq!(tune.precision, 3);
    }

    #[test]
    fn noisy_jpeg_profile_uses_stronger_smoothing_budget() {
        let diag = ImageDiagnostics {
            width: 1024,
            height: 1024,
            has_transparency: false,
            transparent_fraction: 0.0,
            flat_fraction: 0.72,
            transition_fraction: 0.28,
            thin_stroke_density: 0.005,
            jpeg_noise_score: 0.0012,
            estimated_colors: 5,
            profile: ArtworkProfile::NoisyJpegLogo,
        };
        let tune = derive_auto_tuning(&diag);
        assert!(tune.epsilon >= 0.85);
        assert_eq!(tune.precision, 2);
    }

    #[test]
    fn noisy_jpeg_with_fine_text_tightens_epsilon_for_crisp_letters() {
        let diag = ImageDiagnostics {
            width: 571,
            height: 1024,
            has_transparency: false,
            transparent_fraction: 0.0,
            flat_fraction: 0.75,
            transition_fraction: 0.25,
            thin_stroke_density: 0.025,
            jpeg_noise_score: 0.0012,
            estimated_colors: 5,
            profile: ArtworkProfile::NoisyJpegLogo,
        };
        let tune = derive_auto_tuning(&diag);
        assert!(tune.epsilon <= 0.70);
        assert_eq!(tune.precision, 2);
    }
}
