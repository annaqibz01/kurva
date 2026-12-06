//! Alpha channel classification and transparent-matte protection for RGBA inputs.

/// Palette index sentinel reserved for transparent pixels (`alpha < ALPHA_OPAQUE_CUTOFF`).
///
/// Matches `kurva_contour::EXTERIOR_COLOR` so transparent boundaries and interior
/// holes are treated as empty exterior space without breaking `IndexedRaster`.
pub const TRANSPARENT_INDEX: u8 = u8::MAX;

/// Alpha coverage threshold separating opaque/foreground material from transparency.
pub const ALPHA_OPAQUE_CUTOFF: u8 = 128;

/// Alpha floor above which a pixel is considered free of matte blending.
pub const ALPHA_PURE_CUTOFF: u8 = 245;

/// Per-pixel transparency role for palette isolation and boundary cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaState {
    /// Fully opaque (`alpha >= 245`), eligible for pure interior region seeding.
    Opaque,
    /// Semi-transparent AA boundary (`128 <= alpha < 245`), excluded from palette seeding.
    Edge,
    /// Transparent background or hole (`alpha < 128`), mapped to `TRANSPARENT_INDEX`.
    Transparent,
}

/// Alpha metadata extracted alongside the RGB buffer.
pub struct AlphaMap {
    pub states: Vec<AlphaState>,
    pub alphas: Vec<u8>,
    #[allow(dead_code)]
    pub has_alpha: bool,
    pub has_transparency: bool,
    pub transparent_count: usize,
}

impl AlphaMap {
    /// Constructs an all-opaque alpha map for raw RGB inputs.
    pub fn all_opaque(pixel_count: usize) -> Self {
        Self {
            states: vec![AlphaState::Opaque; pixel_count],
            alphas: vec![255; pixel_count],
            has_alpha: false,
            has_transparency: false,
            transparent_count: 0,
        }
    }
}

/// Splits interleaved RGBA8 bytes into `(AlphaMap, rgb_bytes)`.
///
/// Rescues isolated 1-px semi-transparent thin strokes (e.g. sub-pixel font stems
/// on transparent PNGs whose center never reaches `ALPHA_PURE_CUTOFF`) by promoting
/// local alpha maxima to `Opaque` only after checking neighbors.
pub fn classify_rgba(rgba_bytes: &[u8], width: usize, height: usize) -> (AlphaMap, Vec<u8>) {
    let total = width * height;
    let mut rgb_bytes = Vec::with_capacity(total * 3);
    let mut states = Vec::with_capacity(total);
    let mut alphas = Vec::with_capacity(total);
    let mut has_alpha = false;
    let mut transparent_count = 0_usize;

    for px in rgba_bytes.as_chunks::<4>().0 {
        let a = px[3];
        if a < 255 {
            has_alpha = true;
        }
        let state = if a < ALPHA_OPAQUE_CUTOFF {
            transparent_count += 1;
            AlphaState::Transparent
        } else if a < ALPHA_PURE_CUTOFF {
            AlphaState::Edge
        } else {
            AlphaState::Opaque
        };

        // Guard against premultiplied dark halos on semi-transparent pixels whose RGB
        // never exceeds their alpha channel.
        if state == AlphaState::Edge && a > 0 && px[0].max(px[1]).max(px[2]) <= a.saturating_add(2)
        {
            let inv = 255.0_f32 / f32::from(a);
            rgb_bytes.push((f32::from(px[0]) * inv).round().clamp(0.0, 255.0) as u8);
            rgb_bytes.push((f32::from(px[1]) * inv).round().clamp(0.0, 255.0) as u8);
            rgb_bytes.push((f32::from(px[2]) * inv).round().clamp(0.0, 255.0) as u8);
        } else {
            rgb_bytes.push(px[0]);
            rgb_bytes.push(px[1]);
            rgb_bytes.push(px[2]);
        }
        states.push(state);
        alphas.push(a);
    }

    let has_transparency = transparent_count > 0;
    let mut map = AlphaMap {
        states,
        alphas,
        has_alpha,
        has_transparency,
        transparent_count,
    };
    if has_alpha {
        rescue_alpha_ridges(&mut map, width, height);
    }
    (map, rgb_bytes)
}

/// Promotes isolated local alpha maxima (`alpha >= 160` with no `Opaque` 8-neighbor)
/// so 1-px anti-aliased glyphs on transparent PNGs can still seed palette regions.
fn rescue_alpha_ridges(map: &mut AlphaMap, width: usize, height: usize) {
    let mut promote = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if map.states[idx] != AlphaState::Edge || map.alphas[idx] < 160 {
                continue;
            }
            let a = map.alphas[idx];
            let mut has_opaque_neighbor = false;
            let mut is_peak = true;
            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    let n_idx = ny as usize * width + nx as usize;
                    if map.states[n_idx] == AlphaState::Opaque {
                        has_opaque_neighbor = true;
                        break;
                    }
                    if map.alphas[n_idx] > a {
                        is_peak = false;
                    }
                }
                if has_opaque_neighbor {
                    break;
                }
            }
            if !has_opaque_neighbor && is_peak {
                promote.push(idx);
            }
        }
    }
    for idx in promote {
        map.states[idx] = AlphaState::Opaque;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_opaque_edge_and_transparent_pixels() {
        let rgba = [
            255, 0, 0, 255, // opaque
            90, 0, 0, 180, // premultiplied edge -> un-premultiplied toward red
            0, 0, 0, 40, // transparent
            10, 20, 30, 0, // transparent
        ];
        let (map, rgb) = classify_rgba(&rgba, 2, 2);
        assert!(map.has_alpha);
        assert!(map.has_transparency);
        assert_eq!(map.transparent_count, 2);
        assert_eq!(
            map.states,
            [
                AlphaState::Opaque,
                AlphaState::Edge,
                AlphaState::Transparent,
                AlphaState::Transparent,
            ]
        );
        assert!(rgb[3] > 120);
    }

    #[test]
    fn opaque_rgba_fast_check_reports_no_transparency() {
        let rgba = [10, 20, 30, 255, 40, 50, 60, 255];
        let (map, rgb) = classify_rgba(&rgba, 2, 1);
        assert!(!map.has_alpha);
        assert!(!map.has_transparency);
        assert_eq!(map.transparent_count, 0);
        assert_eq!(rgb, [10, 20, 30, 40, 50, 60]);
    }
}
