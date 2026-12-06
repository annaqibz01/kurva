//! Concentric arc center alignment and reflective/repeated-shape consistency
//! for [`VectorGraph`] post-simplification regularity.

use std::collections::BTreeMap;

use kurva_types::{Point2D, VectorGraph};

const EPS: f64 = 1.0e-9;
const MAX_CENTER_CLUSTER_DIST: f64 = 0.5;
const MAX_ARC_RESIDUAL: f64 = 0.5;

struct ArcFit {
    chain_idx: usize,
    center: Point2D<f64>,
    length: f64,
}

/// Cluster circular/elliptical arc centers within `0.5` px and snap them to their
/// length-weighted shared center.
pub(crate) fn align_concentric_centers(graph: &mut VectorGraph) {
    let mut arcs = Vec::new();
    for (idx, chain) in graph.chains.iter().enumerate() {
        if let Some((center, length)) = fit_chain_arc(&chain.samples) {
            arcs.push(ArcFit {
                chain_idx: idx,
                center,
                length,
            });
        }
    }
    if arcs.len() < 2 {
        return;
    }

    let mut visited = vec![false; arcs.len()];
    for i in 0..arcs.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut cluster = vec![i];
        for j in (i + 1)..arcs.len() {
            if !visited[j]
                && arcs[i].center.distance_squared(arcs[j].center)
                    <= MAX_CENTER_CLUSTER_DIST * MAX_CENTER_CLUSTER_DIST
            {
                visited[j] = true;
                cluster.push(j);
            }
        }
        if cluster.len() < 2 {
            continue;
        }
        let mut w_sum = 0.0;
        let mut cx = 0.0;
        let mut cy = 0.0;
        for &k in &cluster {
            let w = arcs[k].length.max(1.0);
            cx += arcs[k].center.x * w;
            cy += arcs[k].center.y * w;
            w_sum += w;
        }
        if w_sum <= EPS {
            continue;
        }
        let shared = Point2D::new(cx / w_sum, cy / w_sum);
        if !shared.x.is_finite() || !shared.y.is_finite() {
            continue;
        }
        for &k in &cluster {
            let delta_x = shared.x - arcs[k].center.x;
            let delta_y = shared.y - arcs[k].center.y;
            let chain = &mut graph.chains[arcs[k].chain_idx];
            let s_node = chain.start_node;
            let e_node = chain.end_node;
            let n = chain.samples.len();
            for (si, p) in chain.samples.iter_mut().enumerate() {
                if (si == 0 && graph.nodes[s_node].pinned)
                    || (si + 1 == n && graph.nodes[e_node].pinned)
                {
                    continue;
                }
                p.x += delta_x;
                p.y += delta_y;
            }
            if !graph.nodes[s_node].pinned {
                graph.nodes[s_node].pos.x += delta_x;
                graph.nodes[s_node].pos.y += delta_y;
            }
            if e_node != s_node && !graph.nodes[e_node].pinned {
                graph.nodes[e_node].pos.x += delta_x;
                graph.nodes[e_node].pos.y += delta_y;
            }
        }
    }
}

/// Group topologically congruent chains by quantized turning-angle signature and apply
/// bounded subpixel averaging across symmetric/repeated instances.
pub(crate) fn enforce_symmetry_and_repetition(graph: &mut VectorGraph) {
    let mut groups: BTreeMap<Vec<i32>, Vec<usize>> = BTreeMap::new();
    for (idx, chain) in graph.chains.iter().enumerate() {
        if chain.samples.len() < 4 {
            continue;
        }
        if let Some(sig) = canonical_turning_signature(&chain.samples) {
            groups.entry(sig).or_default().push(idx);
        }
    }

    for (_sig, indices) in groups {
        if indices.len() < 2 {
            continue;
        }
        let m = graph.chains[indices[0]].samples.len();
        if indices
            .iter()
            .any(|&idx| graph.chains[idx].samples.len() != m)
        {
            continue;
        }
        // Compute normalized local coordinates (relative to chord start->end) and average.
        let mut avg_u = vec![0.0; m];
        let mut avg_v = vec![0.0; m];
        let mut valid_count = 0.0;
        for &idx in &indices {
            let pts = &graph.chains[idx].samples;
            if let Some(uv) = to_chord_frame(pts) {
                for k in 0..m {
                    avg_u[k] += uv[k].0;
                    avg_v[k] += uv[k].1.abs();
                }
                valid_count += 1.0;
            }
        }
        if valid_count < 2.0 {
            continue;
        }
        for k in 0..m {
            avg_u[k] /= valid_count;
            avg_v[k] /= valid_count;
        }

        // Blend each instance 50% toward the consensus shape in its own chord frame.
        for &idx in &indices {
            let chain = &mut graph.chains[idx];
            let (a, b) = (chain.samples[0], chain.samples[m - 1]);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len = (dx * dx + dy * dy).sqrt();
            if len <= EPS {
                continue;
            }
            let (ux, uy) = (dx / len, dy / len);
            let (nx, ny) = (-uy, ux);
            for k in 1..(m - 1) {
                let p = chain.samples[k];
                let cur_v = ((p.x - a.x) * nx + (p.y - a.y) * ny) / len;
                let sign = if cur_v < 0.0 { -1.0 } else { 1.0 };
                let target_x = a.x + (avg_u[k] * ux + sign * avg_v[k] * nx) * len;
                let target_y = a.y + (avg_u[k] * uy + sign * avg_v[k] * ny) * len;
                if target_x.is_finite() && target_y.is_finite() {
                    chain.samples[k].x = 0.75 * p.x + 0.25 * target_x;
                    chain.samples[k].y = 0.75 * p.y + 0.25 * target_y;
                }
            }
        }
    }
}

fn fit_chain_arc(pts: &[Point2D<f64>]) -> Option<(Point2D<f64>, f64)> {
    if pts.len() < 4 {
        return None;
    }
    let center = circumcenter(pts[0], pts[pts.len() / 2], pts[pts.len() - 1])?;
    let radius = center.distance_squared(pts[0]).sqrt();
    if !radius.is_finite() || !(1.0..=1.0e4).contains(&radius) {
        return None;
    }
    if pts
        .iter()
        .any(|&p| (center.distance_squared(p).sqrt() - radius).abs() > MAX_ARC_RESIDUAL)
    {
        return None;
    }
    let length: f64 = pts
        .windows(2)
        .map(|w| w[0].distance_squared(w[1]).sqrt())
        .sum();
    Some((center, length))
}

fn circumcenter(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> Option<Point2D<f64>> {
    let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if d.abs() <= 1.0e-7 {
        return None;
    }
    let (a2, b2, c2) = (
        a.x * a.x + a.y * a.y,
        b.x * b.x + b.y * b.y,
        c.x * c.x + c.y * c.y,
    );
    let ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d;
    let uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d;
    (ux.is_finite() && uy.is_finite()).then_some(Point2D::new(ux, uy))
}

fn canonical_turning_signature(pts: &[Point2D<f64>]) -> Option<Vec<i32>> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let mut fwd = Vec::with_capacity(n - 1);
    fwd.push(n as i32);
    for w in pts.windows(3) {
        let (ax, ay) = (w[1].x - w[0].x, w[1].y - w[0].y);
        let (bx, by) = (w[2].x - w[1].x, w[2].y - w[1].y);
        let (la, lb) = ((ax * ax + ay * ay).sqrt(), (bx * bx + by * by).sqrt());
        if la <= EPS || lb <= EPS {
            return None;
        }
        let deg = ((ax * bx + ay * by) / (la * lb))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        fwd.push((deg / 2.0).round() as i32);
    }
    let mut rev = vec![n as i32];
    rev.extend(fwd[1..].iter().rev().copied());
    Some(if rev < fwd { rev } else { fwd })
}

fn to_chord_frame(pts: &[Point2D<f64>]) -> Option<Vec<(f64, f64)>> {
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1.0 {
        return None;
    }
    let (ux, uy) = (dx / len, dy / len);
    let (nx, ny) = (-uy, ux);
    Some(
        pts.iter()
            .map(|p| {
                let (rx, ry) = (p.x - a.x, p.y - a.y);
                ((rx * ux + ry * uy) / len, (rx * nx + ry * ny) / len)
            })
            .collect(),
    )
}
