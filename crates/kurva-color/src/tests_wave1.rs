use crate::oklab;
use crate::region::dist_sq_oklab;
use crate::{detect_integer_upscale, quantize_rgba, ArtworkProfile, QuantizeOptions};

fn count_micro_islands(indices: &[u8], w: usize, h: usize) -> usize {
    let n = w * h;
    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    let mut micro = 0_usize;
    const DIRS: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let target = indices[start];
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut head = 0_usize;
        while head < queue.len() {
            let curr = queue[head];
            head += 1;
            let cx = (curr % w) as isize;
            let cy = (curr / w) as isize;
            for (dx, dy) in DIRS {
                let (nx, ny) = (cx + dx, cy + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !visited[ni] && indices[ni] == target {
                    visited[ni] = true;
                    queue.push(ni);
                }
            }
        }
        if (1..=3).contains(&queue.len()) {
            micro += 1;
        }
    }
    micro
}

#[test]
fn noisy_aa_and_jpeg_blocks_produce_at_most_two_micro_islands() {
    let (w, h) = (96, 96);
    let mut rgba = vec![255_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let dx = x as f32 - 48.0;
            let dy = y as f32 - 48.0;
            let d = (dx * dx + dy * dy).sqrt();
            let cov = (28.5 - d).clamp(0.0, 1.0);
            let block = (((x / 8) * 7 + (y / 8) * 13) % 5) as f32 - 2.0;
            let ring = if ((x + y) % 2) == 0 { 6.0 } else { -6.0 };
            let noise = block * 3.5 + ring;
            let r = (242.0 * (1.0 - cov) + 24.0 * cov + noise).clamp(0.0, 255.0) as u8;
            let g = (244.0 * (1.0 - cov) + 42.0 * cov + noise).clamp(0.0, 255.0) as u8;
            let b = (246.0 * (1.0 - cov) + 96.0 * cov + noise).clamp(0.0, 255.0) as u8;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
        }
    }
    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize");
    let micro = count_micro_islands(&res.raster.indices, w, h);
    assert!(
        micro <= 2,
        "expected <= 2 micro-islands (1-3 px), got {micro}"
    );
}

#[test]
fn raster_indices_match_nearest_palette_centroid_on_flat_interiors() {
    let (w, h) = (64, 64);
    let mut rgba = vec![255_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let drift = ((x + y) % 3) as u8 * 2;
            let (r, g, b) = if x < 24 {
                (230 - drift, 232 - drift, 235 - drift)
            } else if y < 32 {
                (20 + drift, 60 + drift, 160 + drift)
            } else {
                (200 + drift, 45 + drift, 55 + drift)
            };
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
        }
    }
    let res = quantize_rgba(&rgba, w, h, QuantizeOptions::default()).expect("quantize");
    let pal_lab: Vec<[f32; 3]> = res
        .raster
        .palette
        .iter()
        .map(|c| oklab::from_srgb(*c))
        .collect();
    for y in 4..(h - 4) {
        for x in 4..(w - 4) {
            let i = y * w + x;
            let label = res.raster.indices[i];
            let uniform_3x3 = (-1_isize..=1).all(|dy| {
                (-1_isize..=1).all(|dx| {
                    let ni = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                    res.raster.indices[ni] == label
                })
            });
            if !uniform_3x3 {
                continue;
            }
            let px_lab = oklab::from_srgb(kurva_types::ColorRgb::new(
                rgba[i * 4],
                rgba[i * 4 + 1],
                rgba[i * 4 + 2],
            ));
            let assigned_d = dist_sq_oklab(px_lab, pal_lab[usize::from(label)]);
            let min_d = pal_lab
                .iter()
                .map(|&c| dist_sq_oklab(px_lab, c))
                .fold(f32::INFINITY, f32::min);
            assert!(
                assigned_d <= min_d + 1.0e-3,
                "interior pixel ({x},{y}) assigned idx {label} (d={assigned_d}) is not nearest (min_d={min_d})"
            );
        }
    }
}

#[test]
fn small_crisp_icon_without_upscale_avoids_pixel_art_while_upscaled_sprite_keeps_it() {
    let (w, h) = (96, 96);
    let mut icon = vec![255_u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if (20..76).contains(&x) && (20..76).contains(&y) && x + y > 85 {
                icon[idx] = 20;
                icon[idx + 1] = 45;
                icon[idx + 2] = 140;
            }
        }
    }
    let rgb_icon: Vec<u8> = icon
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    assert_eq!(detect_integer_upscale(&rgb_icon, w, h), None);
    let res_icon = quantize_rgba(&icon, w, h, QuantizeOptions::default()).expect("quantize icon");
    assert_ne!(res_icon.diagnostics.profile, ArtworkProfile::PixelArt);
    assert_eq!(res_icon.diagnostics.profile, ArtworkProfile::CrispLogoText);

    let mut sprite = vec![255_u8; 64 * 64 * 4];
    for by in 0..32 {
        for bx in 0..32 {
            let c = if (bx + by) % 2 == 0 {
                [24, 24, 24, 255]
            } else {
                [240, 240, 240, 255]
            };
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((by * 2 + dy) * 64 + (bx * 2 + dx)) * 4;
                    sprite[idx..idx + 4].copy_from_slice(&c);
                }
            }
        }
    }
    let res_sprite =
        quantize_rgba(&sprite, 64, 64, QuantizeOptions::default()).expect("quantize sprite");
    assert_eq!(res_sprite.diagnostics.profile, ArtworkProfile::PixelArt);
}
