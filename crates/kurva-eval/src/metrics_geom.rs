//! Geometric self-intersection counter and Linux RSS memory sampler.

use kurva_types::{Point2D, VectorPath};

fn orient(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn segments_intersect(a: Point2D<f64>, b: Point2D<f64>, c: Point2D<f64>, d: Point2D<f64>) -> bool {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return false;
    }
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < -1.0e-12) && (o3 * o4 < -1.0e-12)
}

/// Counts non-adjacent self-intersections across all closed vector paths.
pub fn count_self_intersections(paths: &[VectorPath]) -> usize {
    let mut total = 0_usize;
    for path in paths {
        if !path.is_closed || path.segments.len() < 3 {
            continue;
        }
        let mut chords = Vec::with_capacity(path.segments.len() * 4);
        for seg in &path.segments {
            let pts = [
                seg.p0,
                seg.sample(0.25),
                seg.sample(0.5),
                seg.sample(0.75),
                seg.p3,
            ];
            for w in pts.windows(2) {
                if w[0].distance(w[1]) > 1.0e-9 {
                    chords.push((w[0], w[1]));
                }
            }
        }
        let n = chords.len();
        if n < 4 {
            continue;
        }
        for i in 0..n {
            let (a, b) = chords[i];
            for (j, &(c, d)) in chords.iter().enumerate().skip(i + 2) {
                if i == 0 && j + 1 == n {
                    continue;
                }
                if segments_intersect(a, b, c, d) {
                    total += 1;
                }
            }
        }
    }
    total
}

/// Samples peak resident set size in KiB from `/proc/self/status` on Linux.
pub fn read_peak_rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(num) = rest.split_whitespace().next() {
                        if let Ok(kib) = num.parse::<u64>() {
                            return kib;
                        }
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}
