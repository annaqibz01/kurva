//! KMLP v1 binary format parser, schema-hash validator, and runtime override loader.

use std::path::Path;
use thiserror::Error;

use crate::kmlp_codec::{align_up, read_f32_vec, read_u32, read_u64, serialize_kmlp_v1};

pub const KMLP_MAGIC: [u8; 4] = *b"KMLP";
pub const KMLP_VERSION: u32 = 1;
const HEADER_BYTES: usize = 32;
const DESC_BYTES: usize = 16;
pub(crate) const ALIGN_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KmlpModelKind {
    Corner = 1,
    Profile = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KmlpActivation {
    Identity = 0,
    LeakyRelu01 = 1,
}

#[derive(Debug, Error)]
pub enum KmlpError {
    #[error("KMLP buffer truncated: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    #[error("invalid KMLP magic bytes")]
    InvalidMagic,
    #[error("unsupported KMLP version {0}; expected 1")]
    UnsupportedVersion(u32),
    #[error("KMLP model kind mismatch: expected {expected}, got {actual}")]
    ModelKindMismatch { expected: u32, actual: u32 },
    #[error("KMLP feature_schema_hash mismatch: expected 0x{expected:016x}, got 0x{actual:016x}")]
    SchemaHashMismatch { expected: u64, actual: u64 },
    #[error("invalid KMLP header field '{0}'")]
    InvalidHeader(&'static str),
    #[error("invalid KMLP layer {index} descriptor: {reason}")]
    InvalidLayer { index: usize, reason: &'static str },
    #[error("failed to read KMLP file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct KmlpLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: KmlpActivation,
    pub has_residual: bool,
    pub weight_scales: Vec<f32>,
    pub biases: Vec<f32>,
    pub weights_i8: Vec<i8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KmlpModel {
    pub kind: KmlpModelKind,
    pub feature_schema_hash: u64,
    pub temperature: f32,
    pub layers: Vec<KmlpLayer>,
}

/// Deterministic 64-bit FNV-1a hash of ordered feature names.
pub const fn fnv1a_64_feature_names(names: &[&str]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < names.len() {
        let bytes = names[i].as_bytes();
        let mut j = 0;
        while j < bytes.len() {
            hash ^= bytes[j] as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
            j += 1;
        }
        hash ^= b'\n' as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

impl KmlpModel {
    /// Parse and validate a `KMLP` v1 binary buffer against expected kind and schema hash.
    pub fn from_bytes(
        bytes: &[u8],
        expected_kind: KmlpModelKind,
        expected_schema_hash: u64,
    ) -> Result<Self, KmlpError> {
        if bytes.len() < HEADER_BYTES {
            return Err(KmlpError::Truncated {
                expected: HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        if bytes[0..4] != KMLP_MAGIC {
            return Err(KmlpError::InvalidMagic);
        }
        let version = read_u32(bytes, 4)?;
        if version != KMLP_VERSION {
            return Err(KmlpError::UnsupportedVersion(version));
        }
        let raw_kind = read_u32(bytes, 8)?;
        if raw_kind != expected_kind as u32 {
            return Err(KmlpError::ModelKindMismatch {
                expected: expected_kind as u32,
                actual: raw_kind,
            });
        }
        let schema_hash = read_u64(bytes, 12)?;
        if schema_hash != expected_schema_hash {
            return Err(KmlpError::SchemaHashMismatch {
                expected: expected_schema_hash,
                actual: schema_hash,
            });
        }
        let num_layers = read_u32(bytes, 20)? as usize;
        if num_layers == 0 || num_layers > 64 {
            return Err(KmlpError::InvalidHeader("num_layers"));
        }
        let temperature = f32::from_bits(read_u32(bytes, 24)?);
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(KmlpError::InvalidHeader("temperature"));
        }
        let desc_end = HEADER_BYTES + num_layers * DESC_BYTES;
        if bytes.len() < desc_end {
            return Err(KmlpError::Truncated {
                expected: desc_end,
                actual: bytes.len(),
            });
        }
        let mut cursor = align_up(desc_end, ALIGN_BYTES);
        let mut layers = Vec::with_capacity(num_layers);
        let mut prev_out: Option<usize> = None;

        for idx in 0..num_layers {
            let d = HEADER_BYTES + idx * DESC_BYTES;
            let in_dim = read_u32(bytes, d)? as usize;
            let out_dim = read_u32(bytes, d + 4)? as usize;
            let activation = match read_u32(bytes, d + 8)? {
                0 => KmlpActivation::Identity,
                1 => KmlpActivation::LeakyRelu01,
                _ => {
                    return Err(KmlpError::InvalidLayer {
                        index: idx,
                        reason: "unknown activation",
                    })
                }
            };
            let has_residual = match read_u32(bytes, d + 12)? {
                0 => false,
                1 => true,
                _ => {
                    return Err(KmlpError::InvalidLayer {
                        index: idx,
                        reason: "invalid residual flag",
                    })
                }
            };
            if in_dim == 0 || out_dim == 0 || prev_out.is_some_and(|p| p != in_dim) {
                return Err(KmlpError::InvalidLayer {
                    index: idx,
                    reason: "incompatible layer dimensions",
                });
            }
            let (weight_scales, next_off) = read_f32_vec(bytes, cursor, out_dim)?;
            let (biases, w_off) = read_f32_vec(bytes, next_off, out_dim)?;
            let w_len = out_dim.checked_mul(in_dim).ok_or(KmlpError::InvalidLayer {
                index: idx,
                reason: "weight matrix size overflow",
            })?;
            let w_end = w_off.checked_add(w_len).ok_or(KmlpError::Truncated {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
            let w_slice = bytes.get(w_off..w_end).ok_or(KmlpError::Truncated {
                expected: w_end,
                actual: bytes.len(),
            })?;
            cursor = align_up(w_end, ALIGN_BYTES);
            prev_out = Some(out_dim);
            layers.push(KmlpLayer {
                in_dim,
                out_dim,
                activation,
                has_residual,
                weight_scales,
                biases,
                weights_i8: w_slice.iter().map(|&b| b as i8).collect(),
            });
        }
        Ok(Self {
            kind: expected_kind,
            feature_schema_hash: schema_hash,
            temperature,
            layers,
        })
    }

    /// Load a `KMLP` v1 binary file from disk.
    pub fn from_path(
        path: &Path,
        expected_kind: KmlpModelKind,
        expected_schema_hash: u64,
    ) -> Result<Self, KmlpError> {
        let bytes = std::fs::read(path).map_err(|source| KmlpError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(&bytes, expected_kind, expected_schema_hash)
    }

    /// Serialize this model into `KMLP` v1 binary format (64-byte aligned tensor blocks).
    pub fn to_bytes(&self) -> Vec<u8> {
        serialize_kmlp_v1(self)
    }
}

/// Load a model from `env_var` if set and non-empty, otherwise parse `embedded`.
pub fn load_env_or_embedded(
    env_var: &str,
    embedded: &[u8],
    expected_kind: KmlpModelKind,
    expected_schema_hash: u64,
) -> Result<KmlpModel, KmlpError> {
    if let Some(path) = std::env::var_os(env_var) {
        if !path.is_empty() {
            return KmlpModel::from_path(Path::new(&path), expected_kind, expected_schema_hash);
        }
    }
    KmlpModel::from_bytes(embedded, expected_kind, expected_schema_hash)
}
