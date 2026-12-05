//! Topological triple-junction detection across multi-region contours.
//!
//! Vertices shared by >= 3 contour boundary occurrences or >= 3 distinct
//! material colors on a `1.0e-4` grid are locked as `G0` cusps so adjacent
//! regions never drift apart during polygon simplification.

use std::collections::HashSet;

use crate::geometry::V2;

const GRID_SCALE: f64 = 1.0e4;

pub(crate) fn quantize(point: V2) -> (i64, i64) {
    (
        (point.x * GRID_SCALE).round() as i64,
        (point.y * GRID_SCALE).round() as i64,
    )
}

/// Detect all topological triple-junction coordinates across a set of loops.
pub(crate) fn detect_triple_junctions<'a, I>(loops: I) -> HashSet<(i64, i64)>
where
    I: IntoIterator<Item = (u8, &'a [V2])>,
{
    let mut entries: Vec<(i64, i64, u8)> = Vec::new();
    for (color_id, pts) in loops {
        for &point in pts {
            let (x, y) = quantize(point);
            entries.push((x, y, color_id));
        }
    }
    if entries.len() < 3 {
        return HashSet::new();
    }
    entries.sort_unstable();

    let mut out = HashSet::new();
    let mut i = 0_usize;
    while i < entries.len() {
        let (x, y, c0) = entries[i];
        let mut j = i + 1;
        let mut c1 = None;
        let mut third_color = false;
        while j < entries.len() && entries[j].0 == x && entries[j].1 == y {
            let cid = entries[j].2;
            if cid != c0 {
                match c1 {
                    None => c1 = Some(cid),
                    Some(prev) if cid != prev => third_color = true,
                    _ => {}
                }
            }
            j += 1;
        }
        if j - i >= 3 || third_color {
            out.insert((x, y));
        }
        i = j;
    }
    out
}

/// Build a per-vertex boolean mask of locked triple-junction anchors.
pub(crate) fn locked_mask(pts: &[V2], junctions: &HashSet<(i64, i64)>) -> Vec<bool> {
    if junctions.is_empty() {
        return vec![false; pts.len()];
    }
    pts.iter()
        .map(|&point| junctions.contains(&quantize(point)))
        .collect()
}
