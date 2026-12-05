//! Dual angular visibility cones and the tube-bounded shortcut graph.

use crate::geometry::{EPS, V2};
use crate::view::LoopView;

/// Angular slack absorbing floating-point error at cone boundaries.
const ANGULAR_SLACK: f64 = 1e-12;

/// Admissible shortcut graph stored in compact CSR layout.
pub(crate) struct ShortcutGraph {
    offsets: Vec<usize>,
    edges: Vec<usize>,
}

impl ShortcutGraph {
    #[inline]
    pub(crate) fn successors(&self, i: usize) -> &[usize] {
        &self.edges[self.offsets[i]..self.offsets[i + 1]]
    }

    #[cfg(test)]
    pub(crate) fn from_lists(lists: Vec<Vec<usize>>) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        offsets.push(0);
        let mut edges = Vec::new();
        for mut list in lists {
            list.sort_unstable();
            list.dedup();
            edges.extend_from_slice(&list);
            offsets.push(edges.len());
        }
        Self { offsets, edges }
    }
}

/// A 2D angular visibility cone stored as unit bounding rays `[right, left]` in CCW order.
#[derive(Clone, Copy)]
struct Cone {
    right: V2,
    left: V2,
    mid: V2,
    full: bool,
    empty: bool,
}

impl Cone {
    #[inline]
    fn full() -> Self {
        Self {
            right: V2::new(1.0, 0.0),
            left: V2::new(1.0, 0.0),
            mid: V2::new(1.0, 0.0),
            full: true,
            empty: false,
        }
    }

    #[inline]
    fn contains_ray(right: V2, left: V2, mid: V2, v: V2) -> bool {
        if right.det(left) > 1e-12 {
            right.det(v) >= -ANGULAR_SLACK && v.det(left) >= -ANGULAR_SLACK
        } else {
            mid.dot(v) >= -ANGULAR_SLACK
        }
    }

    /// Intersect the cone with the tangent wedge around `dir` (norm `reach`) of radius `tol`.
    #[inline]
    fn narrow_vec(&mut self, dir: V2, reach: f64, tol: f64) {
        if self.empty {
            return;
        }
        let inv_r = 1.0 / reach;
        let ux = dir.x * inv_r;
        let uy = dir.y * inv_r;
        let (cos_h, sin_h) = if tol >= reach {
            (0.0, 1.0)
        } else {
            let d = (reach * reach - tol * tol).max(0.0).sqrt();
            (d * inv_r, tol * inv_r)
        };
        let r2 = V2::new(ux * cos_h + uy * sin_h, uy * cos_h - ux * sin_h);
        let l2 = V2::new(ux * cos_h - uy * sin_h, uy * cos_h + ux * sin_h);
        let m2 = V2::new(ux, uy);

        if self.full {
            self.right = r2;
            self.left = l2;
            self.mid = m2;
            self.full = false;
            return;
        }

        let r1 = self.right;
        let l1 = self.left;
        let m1 = self.mid;

        let r2_in_1 = Self::contains_ray(r1, l1, m1, r2);
        let l2_in_1 = Self::contains_ray(r1, l1, m1, l2);
        let r1_in_2 = Self::contains_ray(r2, l2, m2, r1);
        let l1_in_2 = Self::contains_ray(r2, l2, m2, l1);

        let (nr, nl) = if r2_in_1 && l2_in_1 {
            if r1.det(l1) <= 1e-12 && r2.det(l2) <= 1e-12 && m1.dot(m2) < -0.5 {
                self.empty = true;
                return;
            }
            (r2, l2)
        } else if r1_in_2 && l1_in_2 {
            (r1, l1)
        } else if r2_in_1 && l1_in_2 {
            (r2, l1)
        } else if r1_in_2 && l2_in_1 {
            (r1, l2)
        } else {
            self.empty = true;
            return;
        };

        self.right = nr;
        self.left = nl;
        let sum = nr.add(nl);
        let sum_sq = sum.dot(sum);
        self.mid = if sum_sq > 1e-18 {
            sum.scale(sum_sq.sqrt().recip())
        } else {
            V2::new(-nr.y, nr.x)
        };
    }

    #[inline]
    fn admits_vec(&self, chord: V2, chord_len: f64) -> bool {
        if self.empty {
            return false;
        }
        if self.full {
            return true;
        }
        let slack = ANGULAR_SLACK * chord_len;
        if self.right.det(self.left) > 1e-12 {
            self.right.det(chord) >= -slack && chord.det(self.left) >= -slack
        } else {
            self.mid.dot(chord) >= -slack
        }
    }
}

/// Build `G_wedge` intersected with `G_tube`, plus the chords forced by pre-collapse.
///
/// Forward cones are swept with `j` ascending and backward cones with `i` descending,
/// so both intersections are maintained incrementally and the graph costs
/// `O(n * span)` cone work plus `O(n * span^2)` tube verification.
pub(crate) fn build(
    view: &LoopView,
    keep: &[bool],
    forced: &[(usize, usize)],
    span: usize,
) -> ShortcutGraph {
    let total = view.pts.len();
    let span = span.clamp(1, total.saturating_sub(1));
    let cusp_prefix = cusp_prefix_sums(view);
    let words = span.div_ceil(64);
    let mut forward = vec![0_u64; total * words];

    for i in 0..total {
        if !keep[i] || i + 1 >= total {
            continue;
        }
        let pi = view.pts[i];
        let mut cone = Cone::full();
        let row = i * words;
        for step in 1..=span {
            let j = i + step;
            if j >= total || spans_cusp(&cusp_prefix, i, j) {
                break;
            }
            if step >= 2 {
                let k = j - 1;
                let dk = view.pts[k].sub(pi);
                let reach_sq = dk.x * dk.x + dk.y * dk.y;
                if reach_sq > EPS * EPS {
                    cone.narrow_vec(dk, reach_sq.sqrt(), view.eps[k]);
                    if cone.empty {
                        break;
                    }
                }
            }
            if !keep[j] {
                continue;
            }
            let chord = view.pts[j].sub(pi);
            let chord_sq = chord.x * chord.x + chord.y * chord.y;
            if chord_sq <= EPS * EPS {
                continue;
            }
            if cone.full || cone.admits_vec(chord, chord_sq.sqrt()) {
                let bit = step - 1;
                forward[row + (bit >> 6)] |= 1_u64 << (bit & 63);
            }
        }
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(total * 2 + forced.len());
    for j in 0..total {
        if !keep[j] || j == 0 {
            continue;
        }
        let pj = view.pts[j];
        let mut cone = Cone::full();
        for step in 1..=span {
            if j < step {
                break;
            }
            let i = j - step;
            if spans_cusp(&cusp_prefix, i, j) {
                break;
            }
            if step >= 2 {
                let k = i + 1;
                let dk = view.pts[k].sub(pj);
                let reach_sq = dk.x * dk.x + dk.y * dk.y;
                if reach_sq > EPS * EPS {
                    cone.narrow_vec(dk, reach_sq.sqrt(), view.eps[k]);
                    if cone.empty {
                        break;
                    }
                }
            }
            if !keep[i] {
                continue;
            }
            let bit = step - 1;
            if (forward[i * words + (bit >> 6)] & (1_u64 << (bit & 63))) == 0 {
                continue;
            }
            let chord = view.pts[i].sub(pj);
            let chord_sq = chord.x * chord.x + chord.y * chord.y;
            if chord_sq <= EPS * EPS {
                continue;
            }
            if (!cone.full && !cone.admits_vec(chord, chord_sq.sqrt())) || !tube_fits(view, i, j) {
                continue;
            }
            pairs.push((i, j));
        }
    }
    for &(i, j) in forced {
        if i < j && j < total {
            pairs.push((i, j));
        }
    }

    pairs.sort_unstable();
    pairs.dedup();

    let mut offsets = vec![0_usize; total + 1];
    for &(i, _) in &pairs {
        offsets[i + 1] += 1;
    }
    for i in 0..total {
        offsets[i + 1] += offsets[i];
    }
    let edges: Vec<usize> = pairs.into_iter().map(|(_, j)| j).collect();
    ShortcutGraph { offsets, edges }
}

fn cusp_prefix_sums(view: &LoopView) -> Vec<usize> {
    let mut prefix = vec![0usize; view.pts.len() + 1];
    for index in 0..view.pts.len() {
        prefix[index + 1] = prefix[index] + usize::from(view.cusp[index]);
    }
    prefix
}

/// A shortcut may not bypass a pinned G0 cusp.
fn spans_cusp(prefix: &[usize], left: usize, right: usize) -> bool {
    prefix[right] - prefix[left + 1] > 0
}

struct TubeSegment {
    a: V2,
    b: V2,
    ab: V2,
    inv_sq: f64,
    n: V2,
}

#[inline]
fn point_inside_tube(view: &LoopView, idx: usize, tube: &TubeSegment) -> bool {
    let p = view.pts[idx];
    let eps = view.eps[idx];
    let dx = p.x - tube.a.x;
    let dy = p.y - tube.a.y;
    let perp = (dx * tube.n.x + dy * tube.n.y).abs();
    if perp > eps {
        return false;
    }
    let proj = (dx * tube.ab.x + dy * tube.ab.y) * tube.inv_sq;
    if (0.0..=1.0).contains(&proj) {
        true
    } else {
        V2::segment_distance(p, tube.a, tube.b) <= eps
    }
}

fn tube_fits(view: &LoopView, left: usize, right: usize) -> bool {
    if right <= left + 1 {
        return true;
    }
    let a = view.pts[left];
    let b = view.pts[right];
    let ab = b.sub(a);
    let len_sq = ab.x * ab.x + ab.y * ab.y;
    if len_sq <= EPS * EPS {
        return (left + 1..right).all(|k| view.pts[k].distance(a) <= view.eps[k]);
    }
    let inv_len = len_sq.sqrt().recip();
    let tube = TubeSegment {
        a,
        b,
        ab,
        inv_sq: len_sq.recip(),
        n: V2::new(-ab.y * inv_len, ab.x * inv_len),
    };

    let count = right - left - 1;
    let mid = left + 1 + count / 2;
    if !point_inside_tube(view, mid, &tube) {
        return false;
    }
    if count >= 4 {
        let q1 = left + 1 + count / 4;
        let q3 = left + 1 + (3 * count) / 4;
        if !point_inside_tube(view, q1, &tube) || !point_inside_tube(view, q3, &tube) {
            return false;
        }
    }
    (left + 1..right).all(|k| point_inside_tube(view, k, &tube))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cones_reject_sharply_off_axis_shortcuts() {
        let mut cone = Cone::full();
        let d0 = V2::new(10.0, 0.0);
        cone.narrow_vec(d0, d0.norm(), 1.0);
        let ok = V2::new(10.0, 0.5);
        let bad = V2::new(10.0, 4.0);
        assert!(cone.admits_vec(ok, ok.norm()));
        assert!(!cone.admits_vec(bad, bad.norm()));
        let d1 = V2::new(5.4, 8.4);
        cone.narrow_vec(d1, d1.norm(), 1.0);
        assert!(cone.empty);
    }

    #[test]
    fn saturated_wedge_admits_half_plane_without_trig() {
        let mut cone = Cone::full();
        let d = V2::new(1.0, 0.0);
        cone.narrow_vec(d, d.norm(), 2.0);
        assert!(!cone.empty);
        assert!(cone.admits_vec(V2::new(0.0, 1.0), 1.0));
        assert!(cone.admits_vec(V2::new(0.0, -1.0), 1.0));
        assert!(!cone.admits_vec(V2::new(-0.1, 1.0), (0.01_f64 + 1.0).sqrt()));
    }
}
