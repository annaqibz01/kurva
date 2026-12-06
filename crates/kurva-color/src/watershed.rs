//! Deterministic O(N) edge-aware & hierarchical watershed segmentation in Oklab space.

use crate::error::ColorError;
use crate::oklab;
use kurva_types::{ColorRgb, IndexedRaster, TRANSPARENT_INDEX};

/// Segments an RGBA/RGB buffer via edge-aware Oklab watershed with a bounded region budget.
pub fn segment_edge_aware_watershed(
    rgba_bytes: &[u8],
    width: usize,
    height: usize,
    max_regions: usize,
    smooth_thresh: f32,
) -> Result<IndexedRaster, ColorError> {
    if width == 0 || height == 0 || max_regions == 0 {
        return Err(ColorError::InvalidBufferSize);
    }
    let total = width
        .checked_mul(height)
        .ok_or(ColorError::InvalidBufferSize)?;
    let expected = total.checked_mul(4).ok_or(ColorError::InvalidBufferSize)?;
    if rgba_bytes.len() != expected {
        return Err(ColorError::InvalidBufferSize);
    }

    let mut rgb = Vec::with_capacity(total * 3);
    let mut opaque = Vec::with_capacity(total);
    for px in rgba_bytes.as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
        opaque.push(px[3] >= 128);
    }
    let lab = oklab::raster(&rgb);
    drop(rgb);

    // Pass 1: O(N) edge-aware union-find merging smooth shading ramps (dE <= smooth_thresh).
    let mut parent = vec![-1_i32; total];
    let thresh_sq = smooth_thresh * smooth_thresh;
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if !opaque[i] {
                continue;
            }
            if x + 1 < width && opaque[i + 1] && de_sq(lab[i], lab[i + 1]) <= thresh_sq {
                uf_union(&mut parent, i, i + 1);
            }
            if y + 1 < height && opaque[i + width] && de_sq(lab[i], lab[i + width]) <= thresh_sq {
                uf_union(&mut parent, i, i + width);
            }
        }
    }

    // Condense Pass-1 roots into contiguous component IDs.
    let mut root_to_cid = vec![u32::MAX; total];
    let mut c_sum = Vec::<[f64; 3]>::new();
    let mut c_cnt = Vec::<usize>::new();
    for i in 0..total {
        if !opaque[i] {
            continue;
        }
        let r = uf_find(&mut parent, i);
        let cid = if root_to_cid[r] == u32::MAX {
            let id = c_sum.len() as u32;
            root_to_cid[r] = id;
            c_sum.push([0.0; 3]);
            c_cnt.push(0);
            id
        } else {
            root_to_cid[r]
        };
        let c = cid as usize;
        c_sum[c][0] += f64::from(lab[i][0]);
        c_sum[c][1] += f64::from(lab[i][1]);
        c_sum[c][2] += f64::from(lab[i][2]);
        c_cnt[c] += 1;
    }

    let n_comp = c_sum.len();
    let mut c_lab: Vec<[f32; 3]> = c_sum
        .iter()
        .zip(c_cnt.iter())
        .map(|(s, &n)| {
            let inv = 1.0 / n.max(1) as f64;
            [
                (s[0] * inv) as f32,
                (s[1] * inv) as f32,
                (s[2] * inv) as f32,
            ]
        })
        .collect();

    // Pass 2: Hierarchical RAG merging down to `budget = min(max_regions, 254)`.
    let budget = max_regions.min(254);
    let mut comp_parent = vec![-1_i32; n_comp];
    let mut active = n_comp;
    if active > budget {
        let mut edges = collect_rag_edges(&parent, &root_to_cid, &opaque, width, height);
        edges.sort_unstable();
        edges.dedup();
        let mut scored: Vec<(f32, u32, u32)> = edges
            .into_iter()
            .map(|(a, b)| (de_sq(c_lab[a as usize], c_lab[b as usize]), a, b))
            .collect();
        scored.sort_by(|x, y| {
            x.0.total_cmp(&y.0)
                .then_with(|| (x.1, x.2).cmp(&(y.1, y.2)))
        });

        for (_, a, b) in scored {
            if active <= budget {
                break;
            }
            let ra = uf_find(&mut comp_parent, a as usize);
            let rb = uf_find(&mut comp_parent, b as usize);
            if ra != rb {
                let na = c_cnt[ra];
                let nb = c_cnt[rb];
                let tot = (na + nb).max(1) as f32;
                let merged = [
                    (c_lab[ra][0] * na as f32 + c_lab[rb][0] * nb as f32) / tot,
                    (c_lab[ra][1] * na as f32 + c_lab[rb][1] * nb as f32) / tot,
                    (c_lab[ra][2] * na as f32 + c_lab[rb][2] * nb as f32) / tot,
                ];
                let new_r = uf_union(&mut comp_parent, ra, rb);
                c_lab[new_r] = merged;
                c_cnt[new_r] = na + nb;
                active -= 1;
            }
        }
    }

    // Build final palette (<= 254) and IndexedRaster.
    let mut comp_to_pal = vec![TRANSPARENT_INDEX; n_comp];
    let mut palette = Vec::<ColorRgb>::new();
    for c in 0..n_comp {
        let rc = uf_find(&mut comp_parent, c);
        if comp_to_pal[rc] == TRANSPARENT_INDEX {
            if palette.len() >= 254 {
                comp_to_pal[rc] = 253;
            } else {
                comp_to_pal[rc] = palette.len() as u8;
                palette.push(oklab::to_srgb(c_lab[rc]));
            }
        }
        comp_to_pal[c] = comp_to_pal[rc];
    }
    if palette.is_empty() {
        palette.push(ColorRgb::new(0, 0, 0));
    }

    let mut indices = vec![TRANSPARENT_INDEX; total];
    for i in 0..total {
        if opaque[i] {
            let r = uf_find(&mut parent, i);
            let cid = root_to_cid[r] as usize;
            indices[i] = comp_to_pal[cid];
        }
    }

    IndexedRaster::new(width, height, palette, indices).ok_or(ColorError::InvalidBufferSize)
}

#[inline]
fn de_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

fn uf_find(parent: &mut [i32], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] >= 0 {
        root = parent[root] as usize;
    }
    while parent[x] >= 0 {
        let next = parent[x] as usize;
        parent[x] = root as i32;
        x = next;
    }
    root
}

fn uf_union(parent: &mut [i32], a: usize, b: usize) -> usize {
    let mut ra = uf_find(parent, a);
    let mut rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    if parent[ra] > parent[rb] {
        std::mem::swap(&mut ra, &mut rb);
    }
    parent[ra] += parent[rb];
    parent[rb] = ra as i32;
    ra
}

fn collect_rag_edges(
    parent: &[i32],
    root_to_cid: &[u32],
    opaque: &[bool],
    w: usize,
    h: usize,
) -> Vec<(u32, u32)> {
    let find_const = |mut x: usize| -> u32 {
        while parent[x] >= 0 {
            x = parent[x] as usize;
        }
        root_to_cid[x]
    };
    let mut edges = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !opaque[i] {
                continue;
            }
            let ca = find_const(i);
            if x + 1 < w && opaque[i + 1] {
                let cb = find_const(i + 1);
                if ca != cb {
                    edges.push((ca.min(cb), ca.max(cb)));
                }
            }
            if y + 1 < h && opaque[i + w] {
                let cb = find_const(i + w);
                if ca != cb {
                    edges.push((ca.min(cb), ca.max(cb)));
                }
            }
        }
    }
    edges
}
