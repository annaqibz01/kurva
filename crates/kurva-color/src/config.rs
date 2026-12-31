//! Preset configuration matrix and resolved parameters for `kurva-color`.

use kurva_types::{ColorMode, DetailLevel, MAX_OPAQUE_PALETTE};
use serde::{Deserialize, Serialize};

use crate::error::ColorError;

/// Maximum supported image dimension per axis to guard against untrusted huge allocations.
pub const MAX_IMAGE_DIM: u32 = 16_384;

/// Controls conditional JPEG artifact denoising behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DenoisePolicy {
    /// Detect 8x8 JPEG blocking/ringing; bypass clean PNGs completely.
    #[default]
    Auto,
    /// Never run denoising.
    Off,
    /// Always run conservative edge-preserving denoising.
    Light,
    /// Always run strong chroma deblocking and bilateral smoothing.
    Strong,
}

/// Top-level user configuration for `kurva-color`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorConfig {
    /// Target image category (`Auto` classifies automatically).
    pub mode: ColorMode,
    /// Target detail level controlling palette cap, merge tolerance, and cleanup strength.
    pub level: DetailLevel,
    /// Optional explicit opaque palette cap in `1..=255`.
    pub max_colors_override: Option<u8>,
    /// Override for conditional denoising.
    pub denoise_override: DenoisePolicy,
    /// Whether to detect smooth linear gradient candidate regions.
    pub detect_gradients: bool,
    /// Whether to compute boundary linear-light sub-pixel unmixing samples.
    pub enable_unmix: bool,
}

impl Default for ColorConfig {
    fn default() -> Self {
        Self {
            mode: ColorMode::Auto,
            level: DetailLevel::Med,
            max_colors_override: None,
            denoise_override: DenoisePolicy::Auto,
            detect_gradients: true,
            enable_unmix: true,
        }
    }
}

impl ColorConfig {
    /// Validate configuration invariants before running the pipeline.
    pub fn validate(&self) -> Result<(), ColorError> {
        if let Some(max_c) = self.max_colors_override {
            if max_c == 0 {
                return Err(ColorError::InvalidConfig(
                    "max_colors_override must be in 1..=255".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Concrete numerical thresholds resolved from `(ColorMode, DetailLevel)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedParams {
    /// Maximum opaque palette size (at most `255`).
    pub max_colors: usize,
    /// Perceptual Oklab Delta-E merge threshold for close palette entries.
    pub merge_delta_e: f32,
    /// Rare-accent promotion residual threshold (Oklab Delta-E).
    pub rare_accent_de: f32,
    /// MRF/Potts spatial smoothness penalty `beta`.
    pub mrf_beta: f32,
    /// MRF edge sensitivity sigma in Oklab distance.
    pub mrf_edge_sigma: f32,
    /// Maximum bounded MRF/ICM sweep count (CWE-835).
    pub mrf_max_iters: usize,
    /// Minimum connected-component area before micro-island absorption.
    pub min_island_area: usize,
    /// Maximum bounded K-Means refinement iterations (CWE-835).
    pub kmeans_max_iters: usize,
    /// Denoising strength multiplier relative to detected artifact score.
    pub denoise_bias: f32,
}

/// Resolve calibrated defaults for a concrete non-`Auto` `(mode, level)` pair.
pub fn resolve_params(
    mode: ColorMode,
    level: DetailLevel,
    max_colors_override: Option<u8>,
) -> ResolvedParams {
    let base = match (mode, level) {
        (ColorMode::Logo, DetailLevel::Low) => ResolvedParams {
            max_colors: 8,
            merge_delta_e: 0.065,
            rare_accent_de: 0.14,
            mrf_beta: 0.0085,
            mrf_edge_sigma: 0.055,
            mrf_max_iters: 5,
            min_island_area: 6,
            kmeans_max_iters: 18,
            denoise_bias: 1.20,
        },
        (ColorMode::Logo, DetailLevel::Med) | (ColorMode::Auto, DetailLevel::Med) => {
            ResolvedParams {
                max_colors: 16,
                merge_delta_e: 0.042,
                rare_accent_de: 0.12,
                mrf_beta: 0.0055,
                mrf_edge_sigma: 0.045,
                mrf_max_iters: 5,
                min_island_area: 4,
                kmeans_max_iters: 20,
                denoise_bias: 1.00,
            }
        }
        (ColorMode::Logo, DetailLevel::High) => ResolvedParams {
            max_colors: 32,
            merge_delta_e: 0.028,
            rare_accent_de: 0.10,
            mrf_beta: 0.0030,
            mrf_edge_sigma: 0.038,
            mrf_max_iters: 4,
            min_island_area: 2,
            kmeans_max_iters: 20,
            denoise_bias: 0.75,
        },
        (ColorMode::LogoAa, DetailLevel::Low) => ResolvedParams {
            max_colors: 16,
            merge_delta_e: 0.052,
            rare_accent_de: 0.13,
            mrf_beta: 0.0045,
            mrf_edge_sigma: 0.048,
            mrf_max_iters: 4,
            min_island_area: 4,
            kmeans_max_iters: 20,
            denoise_bias: 1.05,
        },
        (ColorMode::LogoAa, DetailLevel::Med) => ResolvedParams {
            max_colors: 32,
            merge_delta_e: 0.034,
            rare_accent_de: 0.11,
            mrf_beta: 0.0032,
            mrf_edge_sigma: 0.040,
            mrf_max_iters: 4,
            min_island_area: 3,
            kmeans_max_iters: 20,
            denoise_bias: 0.90,
        },
        (ColorMode::LogoAa, DetailLevel::High) => ResolvedParams {
            max_colors: 64,
            merge_delta_e: 0.022,
            rare_accent_de: 0.09,
            mrf_beta: 0.0018,
            mrf_edge_sigma: 0.032,
            mrf_max_iters: 4,
            min_island_area: 2,
            kmeans_max_iters: 20,
            denoise_bias: 0.70,
        },
        (ColorMode::Photo, DetailLevel::Low) => ResolvedParams {
            max_colors: 24,
            merge_delta_e: 0.032,
            rare_accent_de: 0.11,
            mrf_beta: 0.0065,
            mrf_edge_sigma: 0.050,
            mrf_max_iters: 4,
            min_island_area: 8,
            kmeans_max_iters: 18,
            denoise_bias: 1.25,
        },
        (ColorMode::Photo, DetailLevel::Med) => ResolvedParams {
            max_colors: 64,
            merge_delta_e: 0.020,
            rare_accent_de: 0.085,
            mrf_beta: 0.0038,
            mrf_edge_sigma: 0.042,
            mrf_max_iters: 4,
            min_island_area: 4,
            kmeans_max_iters: 18,
            denoise_bias: 0.95,
        },
        (ColorMode::Photo, DetailLevel::High) => ResolvedParams {
            max_colors: 128,
            merge_delta_e: 0.014,
            rare_accent_de: 0.065,
            mrf_beta: 0.0020,
            mrf_edge_sigma: 0.032,
            mrf_max_iters: 3,
            min_island_area: 2,
            kmeans_max_iters: 18,
            denoise_bias: 0.65,
        },
        (ColorMode::Auto, DetailLevel::Low) => {
            return resolve_params(ColorMode::Logo, DetailLevel::Low, max_colors_override)
        }
        (ColorMode::Auto, DetailLevel::High) => {
            return resolve_params(ColorMode::LogoAa, DetailLevel::High, max_colors_override)
        }
    };

    if let Some(cap) = max_colors_override {
        ResolvedParams {
            max_colors: (cap as usize).min(MAX_OPAQUE_PALETTE),
            ..base
        }
    } else {
        base
    }
}
