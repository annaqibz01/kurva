//! Binary encoding/decoding primitives for the `KMLP` v1 64-byte aligned tensor layout.

use crate::kmlp_loader::{KmlpError, KmlpModel, ALIGN_BYTES, KMLP_MAGIC, KMLP_VERSION};

pub(crate) const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset.saturating_add(align - rem)
    }
}

pub(crate) fn read_u32(bytes: &[u8], off: usize) -> Result<u32, KmlpError> {
    let end = off.checked_add(4).ok_or(KmlpError::Truncated {
        expected: usize::MAX,
        actual: bytes.len(),
    })?;
    let s = bytes.get(off..end).ok_or(KmlpError::Truncated {
        expected: end,
        actual: bytes.len(),
    })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn read_u64(bytes: &[u8], off: usize) -> Result<u64, KmlpError> {
    let end = off.checked_add(8).ok_or(KmlpError::Truncated {
        expected: usize::MAX,
        actual: bytes.len(),
    })?;
    let s = bytes.get(off..end).ok_or(KmlpError::Truncated {
        expected: end,
        actual: bytes.len(),
    })?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

pub(crate) fn read_f32_vec(
    bytes: &[u8],
    off: usize,
    count: usize,
) -> Result<(Vec<f32>, usize), KmlpError> {
    let byte_len = count
        .checked_mul(4)
        .ok_or(KmlpError::InvalidHeader("tensor_size"))?;
    let end = off.checked_add(byte_len).ok_or(KmlpError::Truncated {
        expected: usize::MAX,
        actual: bytes.len(),
    })?;
    let slice = bytes.get(off..end).ok_or(KmlpError::Truncated {
        expected: end,
        actual: bytes.len(),
    })?;
    let mut out = Vec::with_capacity(count);
    for c in slice.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*c);
        if !v.is_finite() {
            return Err(KmlpError::InvalidHeader("non-finite tensor element"));
        }
        out.push(v);
    }
    Ok((out, align_up(end, ALIGN_BYTES)))
}

pub(crate) fn serialize_kmlp_v1(model: &KmlpModel) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&KMLP_MAGIC);
    out.extend_from_slice(&KMLP_VERSION.to_le_bytes());
    out.extend_from_slice(&(model.kind as u32).to_le_bytes());
    out.extend_from_slice(&model.feature_schema_hash.to_le_bytes());
    out.extend_from_slice(&(model.layers.len() as u32).to_le_bytes());
    out.extend_from_slice(&model.temperature.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for layer in &model.layers {
        out.extend_from_slice(&(layer.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(layer.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&(layer.activation as u32).to_le_bytes());
        out.extend_from_slice(&(u32::from(layer.has_residual)).to_le_bytes());
    }
    let pad_to_64 = |buf: &mut Vec<u8>| {
        let target = align_up(buf.len(), ALIGN_BYTES);
        buf.resize(target, 0);
    };
    pad_to_64(&mut out);
    for layer in &model.layers {
        for &s in &layer.weight_scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pad_to_64(&mut out);
        for &b in &layer.biases {
            out.extend_from_slice(&b.to_le_bytes());
        }
        pad_to_64(&mut out);
        for &w in &layer.weights_i8 {
            out.push(w as u8);
        }
        pad_to_64(&mut out);
    }
    out
}
