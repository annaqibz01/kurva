//! 3-color barycentric simplex unmixing with sparsity regularization for T/Y-junctions.

/// Maximum normalized residual in linear RGB `[0..1]` space (`~30/255`).
const SIMPLEX_RESIDUAL_TOL_SQ: f32 = (30.0 / 255.0) * (30.0 / 255.0);
/// Sparsity penalty encouraging clean corner snapping when weights are nearly tied.
const SPARSITY_REG: f32 = 0.0012;

/// Solve constrained 3-color barycentric weights `(w0, w1, w2)` with `w0 + w1 + w2 = 1, w_i >= 0`
/// minimizing `||c - (w0*a + w1*b + w2*d)||^2`. Returns `(weights, residual_sq)`.
pub fn solve_barycentric_3(c: [f32; 3], a: [f32; 3], b: [f32; 3], d: [f32; 3]) -> ([f32; 3], f32) {
    let e0 = [a[0] - d[0], a[1] - d[1], a[2] - d[2]];
    let e1 = [b[0] - d[0], b[1] - d[1], b[2] - d[2]];
    let rhs = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];

    let m00 = dot3(e0, e0);
    let m01 = dot3(e0, e1);
    let m11 = dot3(e1, e1);
    let r0 = dot3(e0, rhs);
    let r1 = dot3(e1, rhs);
    let det = m00 * m11 - m01 * m01;

    if det.abs() > 1.0e-8 {
        let w0 = (r0 * m11 - r1 * m01) / det;
        let w1 = (m00 * r1 - m01 * r0) / det;
        let w2 = 1.0 - w0 - w1;
        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
            let recon = [
                w0 * a[0] + w1 * b[0] + w2 * d[0],
                w0 * a[1] + w1 * b[1] + w2 * d[1],
                w0 * a[2] + w1 * b[2] + w2 * d[2],
            ];
            return ([w0, w1, w2], dist_sq3(c, recon));
        }
    }

    // Clamp onto the closest 2-color edge of the simplex.
    let edges = [
        (project_edge(c, a, b), [0usize, 1, 2]),
        (project_edge(c, b, d), [1usize, 2, 0]),
        (project_edge(c, d, a), [2usize, 0, 1]),
    ];
    let mut best_w = [1.0_f32, 0.0, 0.0];
    let mut best_res = f32::INFINITY;
    for ((t, res), idx) in edges {
        if res < best_res {
            best_res = res;
            best_w = [0.0; 3];
            best_w[idx[0]] = t;
            best_w[idx[1]] = 1.0 - t;
        }
    }
    (best_w, best_res)
}

/// Unmix a T/Y-junction pixel with `>= 3` candidate palette labels using 3-color
/// barycentric simplex projection in linear RGB + sparsity regularization.
pub(crate) fn unmix_ternary_simplex(
    c_lin: [f32; 3],
    c_lab: [f32; 3],
    candidates: &[u8],
    palette_lin: &[[f32; 3]],
    neighbor_labs: &[[f32; 3]],
) -> Option<u8> {
    if candidates.len() < 3 {
        return None;
    }
    let cap = candidates.len().min(6);
    let mut best_score = f32::INFINITY;
    let mut best_label: Option<u8> = None;

    // Edge-preserving guided affinity to local neighbors.
    let guided_smooth = compute_guided_smoothness(c_lab, neighbor_labs);

    for i in 0..cap {
        let la = candidates[i];
        let a = palette_lin[usize::from(la)];
        for j in (i + 1)..cap {
            let lb = candidates[j];
            let b = palette_lin[usize::from(lb)];
            for &ld in &candidates[(j + 1)..cap] {
                let d = palette_lin[usize::from(ld)];
                let (w, res_sq) = solve_barycentric_3(c_lin, a, b, d);
                if res_sq > SIMPLEX_RESIDUAL_TOL_SQ {
                    continue;
                }
                let (chosen, max_w) = pick_dominant_weight([la, lb, ld], w);
                let chosen_lin = palette_lin[usize::from(chosen)];
                let end_sq = dist_sq3(c_lin, chosen_lin);
                let reg = SPARSITY_REG * (1.0 - max_w) * (1.0 + guided_smooth);
                let score = res_sq + 0.0015 * end_sq + reg;
                if score < best_score {
                    best_score = score;
                    best_label = Some(chosen);
                }
            }
        }
    }
    best_label
}

fn pick_dominant_weight(labels: [u8; 3], w: [f32; 3]) -> (u8, f32) {
    if w[0] >= w[1] && w[0] >= w[2] {
        (labels[0], w[0])
    } else if w[1] >= w[2] {
        (labels[1], w[1])
    } else {
        (labels[2], w[2])
    }
}

fn compute_guided_smoothness(c_lab: [f32; 3], neighbor_labs: &[[f32; 3]]) -> f32 {
    if neighbor_labs.is_empty() {
        return 0.0;
    }
    let mut w_sum = 0.0_f32;
    for &n_lab in neighbor_labs {
        let dl = c_lab[0] - n_lab[0];
        let da = c_lab[1] - n_lab[1];
        let db = c_lab[2] - n_lab[2];
        let d2 = dl * dl + da * da + db * db;
        w_sum += (-d2 / 0.004).exp();
    }
    (w_sum / neighbor_labs.len() as f32).clamp(0.0, 1.0)
}

fn project_edge(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let denom = dot3(ab, ab);
    if denom < 1.0e-8 {
        return (1.0, dist_sq3(c, a));
    }
    let cb = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let t = (dot3(cb, ab) / denom).clamp(0.0, 1.0);
    let p = [b[0] + t * ab[0], b[1] + t * ab[1], b[2] + t * ab[2]];
    (t, dist_sq3(c, p))
}

#[inline]
fn dot3(u: [f32; 3], v: [f32; 3]) -> f32 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn dist_sq3(u: [f32; 3], v: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (u[0] - v[0], u[1] - v[1], u[2] - v[2]);
    dx * dx + dy * dy + dz * dz
}
