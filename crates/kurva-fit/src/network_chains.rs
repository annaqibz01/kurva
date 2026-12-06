//! Polyline chain decomposition and canonicalization for shared-edge caching.

use std::cmp::Ordering;

use crate::vec2::{dot, sub};
use kurva_types::{Point2D, SimplifiedPolyline};

const KEY_SCALE: f64 = 1.0e6;
pub(crate) type ChainKey = Vec<(i64, i64)>;

pub(crate) fn decompose_chains(polyline: &SimplifiedPolyline) -> (Vec<Vec<Point2D<f64>>>, bool) {
    let points = &polyline.points;
    let count = points.len();
    if count < 2 {
        return (Vec::new(), false);
    }
    if !polyline.is_closed {
        let mut bounds = vec![0];
        bounds.extend(
            polyline
                .corner_indices
                .iter()
                .copied()
                .filter(|&c| c > 0 && c < count - 1),
        );
        bounds.sort_unstable();
        bounds.dedup();
        bounds.push(count - 1);
        let chains = bounds
            .windows(2)
            .filter(|pair| pair[1] > pair[0])
            .map(|pair| points[pair[0]..=pair[1]].to_vec())
            .collect();
        return (chains, false);
    }

    let mut corners: Vec<usize> = polyline
        .corner_indices
        .iter()
        .copied()
        .filter(|&c| c < count)
        .collect();
    corners.sort_unstable();
    corners.dedup();

    if corners.is_empty() {
        let mut ring = points.clone();
        ring.push(points[0]);
        return (vec![ring], true);
    }

    if corners.len() == 1 {
        let c0 = corners[0];
        let c1 = farthest_from(points, c0);
        if c1 != c0 {
            corners.push(c1);
            corners.sort_unstable();
        }
    }

    if corners.len() < 2 {
        let mut ring = points.clone();
        ring.push(points[0]);
        return (vec![ring], false);
    }

    let chains = (0..corners.len())
        .map(|idx| {
            let from = corners[idx];
            let to = corners[(idx + 1) % corners.len()];
            let steps = match (to + count - from) % count {
                0 => count,
                value => value,
            };
            (0..=steps)
                .map(|step| points[(from + step) % count])
                .collect()
        })
        .collect();
    (chains, false)
}

fn farthest_from(points: &[Point2D<f64>], origin: usize) -> usize {
    let p0 = points[origin];
    let mut best_idx = origin;
    let mut best_d2 = -1.0;
    for (idx, &p) in points.iter().enumerate() {
        if idx == origin {
            continue;
        }
        let d = sub(p, p0);
        let d2 = dot(d, d);
        if d2 > best_d2 {
            best_d2 = d2;
            best_idx = idx;
        }
    }
    best_idx
}

fn cmp_point(a: Point2D<f64>, b: Point2D<f64>) -> Ordering {
    a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y))
}

pub(crate) fn canonicalize(chain: &[Point2D<f64>]) -> (Vec<Point2D<f64>>, bool) {
    let last = chain.len() - 1;
    let mut rev = match cmp_point(chain[last], chain[0]) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => {
            let mid = chain[chain.len() / 2];
            let mut order = cmp_point(mid, chain[0]);
            if order == Ordering::Equal {
                order = chain
                    .iter()
                    .rev()
                    .zip(chain.iter())
                    .map(|(&a, &b)| cmp_point(a, b))
                    .find(|&o| o != Ordering::Equal)
                    .unwrap_or(Ordering::Equal);
            }
            order == Ordering::Less
        }
    };
    if cmp_point(chain[last], chain[0]) == Ordering::Equal {
        rev = chain
            .iter()
            .rev()
            .zip(chain.iter())
            .map(|(&a, &b)| cmp_point(a, b))
            .find(|&o| o != Ordering::Equal)
            == Some(Ordering::Less);
    }
    if rev {
        (chain.iter().copied().rev().collect(), true)
    } else {
        (chain.to_vec(), false)
    }
}

pub(crate) fn quantize_chain(chain: &[Point2D<f64>]) -> ChainKey {
    chain
        .iter()
        .map(|p| {
            (
                (p.x * KEY_SCALE).round() as i64,
                (p.y * KEY_SCALE).round() as i64,
            )
        })
        .collect()
}
