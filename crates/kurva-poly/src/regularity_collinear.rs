//! Collinearity unification pass for disconnected straight runs in [`VectorGraph`].

use kurva_types::{Point2D, VectorGraph};

const AXIAL_TOL_DEG: f64 = 1.5;
const COLLINEAR_OFFSET_MAX: f64 = 0.35;
const EPS: f64 = 1.0e-9;

struct StraightRun {
    chain_idx: usize,
    start_idx: usize,
    end_idx: usize,
    nx: f64,
    ny: f64,
    c: f64,
    length: f64,
}

/// Detect disconnected straight runs sharing a common line equation (within
/// `<= 0.35` px perpendicular offset and `<= 1.5 deg` angle difference) and
/// project them onto their length-weighted consensus line.
pub(crate) fn unify_collinear_runs(graph: &mut VectorGraph) {
    let mut runs = Vec::new();
    for (c_idx, chain) in graph.chains.iter().enumerate() {
        for k in 0..chain.samples.len().saturating_sub(1) {
            let a = chain.samples[k];
            let b = chain.samples[k + 1];
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len = (dx * dx + dy * dy).sqrt();
            if len < 2.0 {
                continue;
            }
            let mut nx = -dy / len;
            let mut ny = dx / len;
            if nx < -EPS || (nx.abs() <= EPS && ny < 0.0) {
                nx = -nx;
                ny = -ny;
            }
            let c = -(nx * a.x + ny * a.y);
            runs.push(StraightRun {
                chain_idx: c_idx,
                start_idx: k,
                end_idx: k + 1,
                nx,
                ny,
                c,
                length: len,
            });
        }
    }
    if runs.len() < 2 {
        return;
    }

    let cos_tol = AXIAL_TOL_DEG.to_radians().cos();
    let mut visited = vec![false; runs.len()];
    for i in 0..runs.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut group = vec![i];
        for j in (i + 1)..runs.len() {
            if !visited[j]
                && (runs[i].nx * runs[j].nx + runs[i].ny * runs[j].ny) >= cos_tol
                && (runs[i].c - runs[j].c).abs() <= COLLINEAR_OFFSET_MAX
            {
                visited[j] = true;
                group.push(j);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut w_sum = 0.0;
        let mut nx_sum = 0.0;
        let mut ny_sum = 0.0;
        let mut c_sum = 0.0;
        for &g in &group {
            let w = runs[g].length;
            nx_sum += runs[g].nx * w;
            ny_sum += runs[g].ny * w;
            c_sum += runs[g].c * w;
            w_sum += w;
        }
        let n_len = (nx_sum * nx_sum + ny_sum * ny_sum).sqrt();
        if n_len <= EPS || w_sum <= EPS {
            continue;
        }
        let (nx, ny, c) = (nx_sum / n_len, ny_sum / n_len, c_sum / w_sum);

        for &g in &group {
            let r = &runs[g];
            for idx in [r.start_idx, r.end_idx] {
                let chain = &mut graph.chains[r.chain_idx];
                let n = chain.samples.len();
                let pinned = (idx == 0 && graph.nodes[chain.start_node].pinned)
                    || (idx + 1 == n && graph.nodes[chain.end_node].pinned);
                if pinned {
                    continue;
                }
                let p = chain.samples[idx];
                let dist = nx * p.x + ny * p.y + c;
                let proj = Point2D::new(p.x - dist * nx, p.y - dist * ny);
                if proj.x.is_finite() && proj.y.is_finite() {
                    chain.samples[idx] = proj;
                    if idx == 0 {
                        graph.nodes[chain.start_node].pos = proj;
                    } else if idx + 1 == n {
                        graph.nodes[chain.end_node].pos = proj;
                    }
                }
            }
        }
    }
}
