//! Corner-anchored, reversal-invariant shared-edge Bezier network.
//!
//! Decomposes polylines at `G0` cusps into open corner-to-corner chains,
//! classifies flat chains as exact collinear cubics, and memoizes fitted
//! chains in canonical orientation so shared boundaries between adjacent
//! regions receive bit-identical opposing control points.

use std::collections::HashMap;

use crate::curve::reverse_segment;
use crate::decompose;
use crate::error::FitError;
use crate::network_chains::{canonicalize, decompose_chains, quantize_chain, ChainKey};
use crate::refine;
use kurva_types::{BezierSegment, Point2D, SimplifiedPolyline, VectorPath};

enum ChainTask {
    Open { id: usize, reversed: bool },
    Periodic(usize),
}

/// Fit all polylines through a shared-chain cache so adjacent faces share
/// exact reversed twin `BezierSegment`s along common boundaries.
pub fn fit_network(
    polylines: &[SimplifiedPolyline],
    eps: f64,
) -> Result<Vec<VectorPath>, FitError> {
    let mut cache: HashMap<ChainKey, usize> = HashMap::new();
    let mut unique_open: Vec<Vec<Point2D<f64>>> = Vec::new();
    let mut periodic_rings: Vec<Vec<Point2D<f64>>> = Vec::new();
    let mut path_plans: Vec<(u8, bool, Vec<ChainTask>)> = Vec::with_capacity(polylines.len());

    for polyline in polylines {
        let (chains, periodic) = decompose_chains(polyline);
        let mut tasks = Vec::with_capacity(chains.len());
        for chain in chains {
            if chain.len() < 2 {
                continue;
            }
            if periodic {
                let id = periodic_rings.len();
                periodic_rings.push(chain);
                tasks.push(ChainTask::Periodic(id));
                continue;
            }
            let (canonical, reversed) = canonicalize(&chain);
            let key = quantize_chain(&canonical);
            let id = if let Some(&existing) = cache.get(&key) {
                existing
            } else {
                let id = unique_open.len();
                cache.insert(key, id);
                unique_open.push(canonical);
                id
            };
            tasks.push(ChainTask::Open { id, reversed });
        }
        path_plans.push((polyline.color_id, polyline.is_closed, tasks));
    }

    let total_jobs = unique_open.len() + periodic_rings.len();
    let total_pts: usize = unique_open.iter().map(Vec::len).sum::<usize>()
        + periodic_rings.iter().map(Vec::len).sum::<usize>();
    let threads = if total_jobs >= 8 && total_pts >= 256 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8).min(total_jobs))
            .unwrap_or(1)
    } else {
        1
    };

    let mut open_segs: Vec<Vec<BezierSegment>> = vec![Vec::new(); unique_open.len()];
    let mut periodic_segs: Vec<Vec<BezierSegment>> = vec![Vec::new(); periodic_rings.len()];

    if threads <= 1 {
        for (slot, chain) in open_segs.iter_mut().zip(unique_open.iter()) {
            *slot = decompose::fit_mixed_chain(chain, eps)?;
        }
        for (slot, ring) in periodic_segs.iter_mut().zip(periodic_rings.iter()) {
            *slot = fit_periodic_ring(ring, eps)?;
        }
    } else {
        // Schedule both open chains and periodic rings sorted longest-first for load balance.
        let mut jobs: Vec<(bool, usize, usize)> = Vec::with_capacity(total_jobs);
        for (id, c) in unique_open.iter().enumerate() {
            jobs.push((false, id, c.len()));
        }
        for (id, r) in periodic_rings.iter().enumerate() {
            jobs.push((true, id, r.len()));
        }
        jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));

        let next = std::sync::atomic::AtomicUsize::new(0);
        let result: Result<(), FitError> = std::thread::scope(|scope| {
            let open_ref = &unique_open;
            let ring_ref = &periodic_rings;
            let jobs_ref = &jobs;
            let next_ref = &next;

            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(scope.spawn(
                    move || -> Result<Vec<(bool, usize, Vec<BezierSegment>)>, FitError> {
                        let mut local = Vec::new();
                        loop {
                            let pos = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if pos >= jobs_ref.len() {
                                break;
                            }
                            let (is_ring, id, _) = jobs_ref[pos];
                            let segs = if is_ring {
                                fit_periodic_ring(&ring_ref[id], eps)?
                            } else {
                                decompose::fit_mixed_chain(&open_ref[id], eps)?
                            };
                            local.push((is_ring, id, segs));
                        }
                        Ok(local)
                    },
                ));
            }
            for handle in handles {
                let chunk = handle
                    .join()
                    .map_err(|_| FitError::Internal(String::from("worker thread panicked")))??;
                for (is_ring, id, segs) in chunk {
                    if is_ring {
                        periodic_segs[id] = segs;
                    } else {
                        open_segs[id] = segs;
                    }
                }
            }
            Ok(())
        });
        result?;
    }

    let mut paths = Vec::with_capacity(path_plans.len());
    for (color_id, is_closed, tasks) in path_plans {
        let mut segments = Vec::new();
        for task in tasks {
            match task {
                ChainTask::Open { id, reversed } => {
                    let fitted = &open_segs[id];
                    if reversed {
                        segments.extend(fitted.iter().rev().copied().map(reverse_segment));
                    } else {
                        segments.extend_from_slice(fitted);
                    }
                }
                ChainTask::Periodic(id) => {
                    segments.extend_from_slice(&periodic_segs[id]);
                }
            }
        }
        paths.push(VectorPath {
            color_id,
            segments,
            is_closed,
        });
    }
    Ok(paths)
}

pub(crate) fn fit_periodic_ring(
    ring: &[Point2D<f64>],
    eps: f64,
) -> Result<Vec<BezierSegment>, FitError> {
    if let Some(segments) = crate::circle::fit_closed_circle(ring, eps * 1.25) {
        return Ok(segments);
    }
    if let Some(segments) = crate::ellipse::fit_closed_ellipse(ring, eps) {
        return Ok(segments);
    }
    if let Some(segments) = crate::rounded_rect::fit_rounded_rect(ring, eps) {
        return Ok(segments);
    }
    if ring.len() >= 5 {
        let distinct = &ring[..ring.len() - 1];
        let runs = decompose::find_straight_runs(distinct, eps);
        if let Some(&(start, end)) = runs.iter().max_by_key(|&&(a, b)| b - a) {
            if distinct[start].distance(distinct[end]) >= 12.0 {
                let n = distinct.len();
                let mut rotated = Vec::with_capacity(n + 1);
                for step in 0..=n {
                    rotated.push(distinct[(start + step) % n]);
                }
                return decompose::fit_mixed_chain(&rotated, eps);
            }
        }
        if let Some((start, _)) = distinct.iter().enumerate().min_by(|a, b| {
            a.1.y
                .total_cmp(&b.1.y)
                .then_with(|| a.1.x.total_cmp(&b.1.x))
        }) {
            let n = distinct.len();
            let mut rotated = Vec::with_capacity(n + 1);
            for step in 0..=n {
                rotated.push(distinct[(start + step) % n]);
            }
            return refine::fit_arc(&rotated, eps, true);
        }
    }
    refine::fit_arc(ring, eps, true)
}
