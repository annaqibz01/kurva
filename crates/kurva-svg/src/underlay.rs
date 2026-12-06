//! Layer grouping, deterministic ordering and the gapless base underlay.

use kurva_types::{ColorRgb, VectorPath};

use crate::ascii::IntToFixedASCII;
use crate::lattice::Lattice;

/// Every path that shares one palette slot.
pub(crate) struct Layer<'a> {
    pub(crate) color_id: u8,
    pub(crate) paths: Vec<&'a VectorPath>,
    /// Net area magnitude, in lattice units squared, after hole subtraction.
    pub(crate) double_area: i128,
}

impl<'a> Layer<'a> {
    pub(crate) fn from_parts(color_id: u8, paths: Vec<&'a VectorPath>, double_area: i128) -> Self {
        Self {
            color_id,
            paths,
            double_area,
        }
    }
}

/// Groups `paths` by color id, largest net layer first, suppressing fully filled holes.
pub(crate) fn group<'a>(paths: &'a [VectorPath], lattice: Lattice) -> Vec<Layer<'a>> {
    let mut ordered: Vec<&VectorPath> = paths.iter().collect();
    ordered.sort_by_key(|path| path.color_id);

    let mut layers: Vec<(u8, Vec<&'a VectorPath>, i128)> = Vec::new();
    for path in ordered {
        let area = signed_double_area(path, lattice);
        let joined = match layers.last_mut() {
            Some(entry) if entry.0 == path.color_id => {
                entry.1.push(path);
                entry.2 += area;
                true
            }
            _ => false,
        };
        if !joined {
            layers.push((path.color_id, vec![path], area));
        }
    }

    let mut final_layers: Vec<Layer<'a>> = layers
        .into_iter()
        .map(|(color_id, layer_paths, signed_sum)| Layer {
            color_id,
            paths: layer_paths,
            double_area: signed_sum.abs(),
        })
        .collect();

    final_layers.sort_by(|left, right| {
        right
            .double_area
            .cmp(&left.double_area)
            .then(left.color_id.cmp(&right.color_id))
    });
    crate::containment::suppress_enclosed_holes(final_layers, lattice)
}

/// Base underlay color when a single layer covers at least half the canvas,
/// or when multiple layers collectively cover at least 95% of an opaque canvas.
pub(crate) fn background(
    layers: &[Layer<'_>],
    palette: &[ColorRgb],
    width: usize,
    height: usize,
    lattice: Lattice,
) -> Option<ColorRgb> {
    let dominant = layers.first()?;
    let scale = i128::from(lattice.divisor());
    let canvas = width as i128 * height as i128 * scale * scale;
    let total_double_area: i128 = layers.iter().map(|layer| layer.double_area).sum();
    let full_partition = layers.len() > 1 && total_double_area * 10 >= canvas * 19;
    if dominant.double_area < canvas && !full_partition {
        return None;
    }
    palette.get(usize::from(dominant.color_id)).copied()
}

/// Emits the full-canvas base rectangle that defeats background bleed.
pub(crate) fn emit_rect(out: &mut IntToFixedASCII, width: usize, height: usize, color: ColorRgb) {
    out.push_bytes(b"<rect width=\"");
    out.push_unsigned(width as u64);
    out.push_bytes(b"\" height=\"");
    out.push_unsigned(height as u64);
    out.push_bytes(b"\" fill=\"");
    out.push_hex(color);
    out.push_bytes(b"\"/>");
}

pub(crate) fn signed_double_area(path: &VectorPath, lattice: Lattice) -> i128 {
    let Some(first) = path.segments.first() else {
        return 0;
    };
    let start = lattice.point(first.p0.x, first.p0.y);
    let mut previous = start;
    let mut total = 0_i128;
    for segment in &path.segments {
        let end = lattice.point(segment.p3.x, segment.p3.y);
        total +=
            i128::from(previous.x) * i128::from(end.y) - i128::from(previous.y) * i128::from(end.x);
        previous = end;
    }
    total +=
        i128::from(previous.x) * i128::from(start.y) - i128::from(previous.y) * i128::from(start.x);
    total
}
