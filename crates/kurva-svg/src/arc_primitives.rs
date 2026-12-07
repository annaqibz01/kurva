//! Primitive-to-SVG command emission (native `A` arcs, `L`, `Q`, `C`).

use std::f64::consts::PI;
use std::fmt::Write as _;

use kurva_types::{CurvePrimitive, GraphChain, Point2D};

const MIN_ARC_RADIUS: f64 = 1.0e-6;

/// Returns `true` if any primitive in the slice is a usable non-degenerate arc.
pub fn has_usable_arc(primitives: &[CurvePrimitive]) -> bool {
    primitives.iter().any(|p| match *p {
        CurvePrimitive::CircularArc {
            radius,
            sweep_angle,
            ..
        } => radius.is_finite() && radius > MIN_ARC_RADIUS && sweep_angle.is_finite(),
        CurvePrimitive::EllipticalArc {
            rx,
            ry,
            sweep_angle,
            ..
        } => {
            rx.is_finite()
                && ry.is_finite()
                && rx > MIN_ARC_RADIUS
                && ry > MIN_ARC_RADIUS
                && sweep_angle.is_finite()
        }
        _ => false,
    })
}

/// Append SVG path commands for `chain.primitives` into `d`.
pub fn append_primitives(
    chain: &GraphChain,
    reversed: bool,
    prec: usize,
    started: &mut bool,
    d: &mut String,
) {
    let iter: Box<dyn Iterator<Item = &CurvePrimitive>> = if reversed {
        Box::new(chain.primitives.iter().rev())
    } else {
        Box::new(chain.primitives.iter())
    };
    for prim in iter {
        match *prim {
            CurvePrimitive::Line { start, end } => {
                let (p0, p1) = if reversed { (end, start) } else { (start, end) };
                ensure_move(p0, prec, started, d);
                let _ = write!(d, " L{:.prec$},{:.prec$}", p1.x, p1.y);
            }
            CurvePrimitive::QuadBezier { p0, p1, p2 } => {
                let (a, b, c) = if reversed { (p2, p1, p0) } else { (p0, p1, p2) };
                ensure_move(a, prec, started, d);
                let _ = write!(
                    d,
                    " Q{:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                    b.x, b.y, c.x, c.y
                );
            }
            CurvePrimitive::CubicBezier(seg) => {
                let s = if reversed {
                    kurva_types::reverse_bezier(seg)
                } else {
                    seg
                };
                ensure_move(s.p0, prec, started, d);
                let _ = write!(
                    d,
                    " C{:.prec$},{:.prec$} {:.prec$},{:.prec$} {:.prec$},{:.prec$}",
                    s.p1.x, s.p1.y, s.p2.x, s.p2.y, s.p3.x, s.p3.y
                );
            }
            CurvePrimitive::CircularArc {
                center,
                radius,
                start_angle,
                sweep_angle,
            } if radius.is_finite() && radius > MIN_ARC_RADIUS && sweep_angle.is_finite() => {
                emit_elliptical_arc(
                    center,
                    radius,
                    radius,
                    0.0,
                    start_angle,
                    sweep_angle,
                    reversed,
                    prec,
                    started,
                    d,
                );
            }
            CurvePrimitive::EllipticalArc {
                center,
                rx,
                ry,
                rotation,
                start_angle,
                sweep_angle,
            } if rx.is_finite()
                && ry.is_finite()
                && rx > MIN_ARC_RADIUS
                && ry > MIN_ARC_RADIUS
                && sweep_angle.is_finite() =>
            {
                emit_elliptical_arc(
                    center,
                    rx,
                    ry,
                    rotation,
                    start_angle,
                    sweep_angle,
                    reversed,
                    prec,
                    started,
                    d,
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_elliptical_arc(
    center: Point2D<f64>,
    rx: f64,
    ry: f64,
    rotation: f64,
    start_angle: f64,
    sweep_angle: f64,
    reversed: bool,
    prec: usize,
    started: &mut bool,
    d: &mut String,
) {
    let (a0, sweep) = if reversed {
        (start_angle + sweep_angle, -sweep_angle)
    } else {
        (start_angle, sweep_angle)
    };
    ensure_move(eval_ellipse(center, rx, ry, rotation, a0), prec, started, d);

    let rot_deg = rotation.to_degrees();
    let sweep_flag = if sweep >= 0.0 { 1 } else { 0 };
    if sweep.abs() >= 2.0 * PI - 1.0e-6 {
        let mid = eval_ellipse(center, rx, ry, rotation, a0 + 0.5 * sweep);
        let end = eval_ellipse(center, rx, ry, rotation, a0 + sweep);
        let _ = write!(
            d,
            " A{rx:.prec$},{ry:.prec$} {rot_deg:.prec$} 0 {sweep_flag} {:.prec$},{:.prec$}",
            mid.x, mid.y
        );
        let _ = write!(
            d,
            " A{rx:.prec$},{ry:.prec$} {rot_deg:.prec$} 0 {sweep_flag} {:.prec$},{:.prec$}",
            end.x, end.y
        );
    } else {
        let large_arc = if sweep.abs() > PI { 1 } else { 0 };
        let end = eval_ellipse(center, rx, ry, rotation, a0 + sweep);
        let _ = write!(
            d,
            " A{rx:.prec$},{ry:.prec$} {rot_deg:.prec$} {large_arc} {sweep_flag} {:.prec$},{:.prec$}",
            end.x, end.y
        );
    }
}

fn eval_ellipse(center: Point2D<f64>, rx: f64, ry: f64, rotation: f64, angle: f64) -> Point2D<f64> {
    let (sa, ca) = angle.sin_cos();
    let (sr, cr) = rotation.sin_cos();
    let lx = rx * ca;
    let ly = ry * sa;
    Point2D::new(center.x + lx * cr - ly * sr, center.y + lx * sr + ly * cr)
}

pub fn ensure_move(pt: Point2D<f64>, prec: usize, started: &mut bool, d: &mut String) {
    if !*started {
        let _ = write!(d, "M{:.prec$},{:.prec$}", pt.x, pt.y);
        *started = true;
    }
}
