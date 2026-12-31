//! Cheap deterministic local tile analysis for photographic Auto-mode classification.
//!
//! Global `unique_color_ratio` alone misclassifies portraits with large flat backgrounds
//! as `logo-aa`. Evaluating `16x16` tiles detects localized continuous-tone content
//! (skin gradients, soft shadows, hair) without being diluted by uniform backdrop areas.

use crate::colorspace::WorkingBuffer;

const TILE_SIZE: usize = 16;
const MIN_OPAQUE_PER_TILE: usize = 128;
const PHOTO_MIN_UNIQUE_5BIT: usize = 10;
const PHOTO_MIN_SMOOTH_RATIO: f32 = 0.70;
const PHOTO_MAX_HARD_RATIO: f32 = 0.02;
const MAX_SAMPLED_TILES: usize = 256;

/// Fraction of opaque `16x16` tiles exhibiting continuous-tone photographic diversity
/// (many unique 5-bit colors, dominant smooth transitions, and minimal hard step edges).
pub fn measure_local_photo_tile_ratio(buf: &WorkingBuffer) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let tiles_x = w / TILE_SIZE;
    let tiles_y = h / TILE_SIZE;
    let total_tiles = tiles_x * tiles_y;
    if total_tiles == 0 {
        return 0.0;
    }

    // Deterministic stride caps work to at most ~MAX_SAMPLED_TILES tiles on huge images.
    let stride = if total_tiles > MAX_SAMPLED_TILES {
        ((total_tiles as f64 / MAX_SAMPLED_TILES as f64)
            .sqrt()
            .ceil() as usize)
            .max(1)
    } else {
        1
    };

    let mut keys = Vec::with_capacity(TILE_SIZE * TILE_SIZE);
    let mut active_tiles = 0u32;
    let mut photo_tiles = 0u32;

    let mut ty = 0usize;
    while ty < tiles_y {
        let mut tx = 0usize;
        while tx < tiles_x {
            let stats = analyze_tile(buf, tx * TILE_SIZE, ty * TILE_SIZE, &mut keys);
            if stats.opaque >= MIN_OPAQUE_PER_TILE {
                active_tiles += 1;
                if stats.unique >= PHOTO_MIN_UNIQUE_5BIT
                    && stats.smooth_ratio >= PHOTO_MIN_SMOOTH_RATIO
                    && stats.hard_ratio <= PHOTO_MAX_HARD_RATIO
                {
                    photo_tiles += 1;
                }
            }
            tx += stride;
        }
        ty += stride;
    }

    if active_tiles == 0 {
        return 0.0;
    }
    (photo_tiles as f64 / active_tiles as f64) as f32
}

struct TileStats {
    opaque: usize,
    unique: usize,
    smooth_ratio: f32,
    hard_ratio: f32,
}

fn analyze_tile(buf: &WorkingBuffer, x0: usize, y0: usize, keys: &mut Vec<u16>) -> TileStats {
    let w = buf.width as usize;
    keys.clear();
    let mut opaque = 0usize;
    let mut pairs = 0u32;
    let mut smooth_pairs = 0u32;
    let mut hard_pairs = 0u32;

    for dy in 0..TILE_SIZE {
        let y = y0 + dy;
        let row = y * w;
        for dx in 0..TILE_SIZE {
            let idx = row + x0 + dx;
            if buf.alpha[idx] < 240 {
                continue;
            }
            opaque += 1;
            let c = buf.srgb[idx];
            let key =
                (((c[0] >> 3) as u16) << 10) | (((c[1] >> 3) as u16) << 5) | ((c[2] >> 3) as u16);
            keys.push(key);

            if dx + 1 < TILE_SIZE && buf.alpha[idx + 1] >= 240 {
                let d = channel_max_diff(c, buf.srgb[idx + 1]);
                pairs += 1;
                if (1..=14).contains(&d) {
                    smooth_pairs += 1;
                } else if d > 28 {
                    hard_pairs += 1;
                }
            }
            if dy + 1 < TILE_SIZE && buf.alpha[idx + w] >= 240 {
                let d = channel_max_diff(c, buf.srgb[idx + w]);
                pairs += 1;
                if (1..=14).contains(&d) {
                    smooth_pairs += 1;
                } else if d > 28 {
                    hard_pairs += 1;
                }
            }
        }
    }

    keys.sort_unstable();
    keys.dedup();
    let (smooth_ratio, hard_ratio) = if pairs == 0 {
        (0.0, 0.0)
    } else {
        let inv = 1.0 / pairs as f64;
        (
            (smooth_pairs as f64 * inv) as f32,
            (hard_pairs as f64 * inv) as f32,
        )
    };
    TileStats {
        opaque,
        unique: keys.len(),
        smooth_ratio,
        hard_ratio,
    }
}

#[inline]
fn channel_max_diff(a: [u8; 3], b: [u8; 3]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}
