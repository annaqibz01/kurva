use super::*;
use kurva_types::{BezierSegment, Point2D};

fn point(value: (f64, f64)) -> Point2D<f64> {
    Point2D {
        x: value.0,
        y: value.1,
    }
}

fn cubic(
    start: (f64, f64),
    first: (f64, f64),
    second: (f64, f64),
    end: (f64, f64),
) -> BezierSegment {
    BezierSegment {
        p0: point(start),
        p1: point(first),
        p2: point(second),
        p3: point(end),
    }
}

fn square(color_id: u8) -> VectorPath {
    VectorPath {
        color_id,
        is_closed: true,
        segments: vec![
            cubic((0.0, 0.0), (2.0, 0.0), (6.0, 0.0), (8.0, 0.0)),
            cubic((8.0, 0.0), (8.0, 2.0), (8.0, 6.0), (8.0, 8.0)),
            cubic((8.0, 8.0), (6.0, 8.0), (2.0, 8.0), (0.0, 8.0)),
            cubic((0.0, 8.0), (0.0, 6.0), (0.0, 2.0), (0.0, 0.0)),
        ],
    }
}

fn ink() -> ColorRgb {
    ColorRgb { r: 0, g: 0, b: 0 }
}

fn paper() -> ColorRgb {
    ColorRgb {
        r: 255,
        g: 255,
        b: 255,
    }
}

#[test]
fn canvas_and_palette_validation() {
    let empty = render_svg(&[], &[], 0, 8);
    assert!(matches!(empty, Err(SvgError::EmptyCanvas { width: 0, .. })));
    let flat = render_svg(&[], &[], 8, 0);
    assert!(matches!(flat, Err(SvgError::EmptyCanvas { height: 0, .. })));

    let palette = [ink()];
    let stray = render_svg(&[square(1)], &palette, 8, 8);
    assert!(matches!(stray, Err(SvgError::PaletteOutOfRange)));
    assert!(render_svg(&[square(0)], &palette, 8, 8).is_ok());
}

#[test]
fn compound_path_layer_grouping() {
    let document = render_svg(&[square(0), square(0), square(0)], &[ink()], 8, 8).unwrap();
    assert_eq!(document.matches("<path ").count(), 1);
    assert_eq!(document.matches("fill-rule=\"nonzero\"").count(), 1);
    assert!(document.contains("fill=\"#000000\""));
}

#[test]
fn base_underlay_precedes_the_layers() {
    let document = render_svg(&[square(1), square(0)], &[ink(), paper()], 8, 8).unwrap();
    let rect = document
        .find("<rect")
        .expect("dominant layer emits a base rect");
    let path = document.find("<path").expect("layers emit paths");
    assert!(rect < path);
    assert!(document.contains("<rect width=\"8\" height=\"8\" fill=\"#000000\"/>"));
}

#[test]
fn bit_identical_deterministic_output() {
    let paths = [
        square(0),
        VectorPath {
            color_id: 1,
            is_closed: false,
            segments: vec![
                cubic((1.0, 1.0), (2.5, 0.25), (5.5, 7.75), (7.0, 3.0)),
                cubic((7.0, 3.0), (6.0, 5.0), (3.0, 6.0), (1.5, 2.5)),
            ],
        },
    ];
    let palette = [ink(), paper()];
    let first = render_svg(&paths, &palette, 8, 8).expect("valid canvas");
    let second = render_svg(&paths, &palette, 8, 8).expect("valid canvas");
    assert_eq!(first, second);
    assert!(first.starts_with("<svg "));
    assert!(first.ends_with("</svg>"));
}

#[test]
fn render_svg_emits_envelope_and_rejects_empty_canvas() {
    let document = render_svg(&[], &[], 8, 8);
    assert!(matches!(document, Ok(ref d) if d.starts_with("<svg") && d.ends_with("</svg>")));
    assert!(render_svg(&[], &[], 0, 8).is_err());
}

#[test]
fn write_svg_matches_render_svg_and_compresses_collinear_cubics() {
    let diag = VectorPath {
        color_id: 0,
        is_closed: true,
        segments: vec![
            cubic(
                (0.0, 0.0),
                (1.0 / 3.0, 2.0 / 3.0),
                (2.0 / 3.0, 4.0 / 3.0),
                (1.0, 2.0),
            ),
            cubic((1.0, 2.0), (1.0, 4.0), (1.0, 6.0), (1.0, 8.0)),
            cubic((1.0, 8.0), (2.0 / 3.0, 8.0), (1.0 / 3.0, 8.0), (0.0, 8.0)),
            cubic((0.0, 8.0), (0.0, 6.0), (0.0, 2.0), (0.0, 0.0)),
        ],
    };
    let paths = [square(1), diag];
    let palette = [ink(), paper()];
    let rendered = render_svg(&paths, &palette, 8, 8).expect("render_svg");
    let mut streamed = Vec::new();
    write_svg(&mut streamed, &paths, &palette, 8, 8).expect("write_svg");
    assert_eq!(streamed, rendered.as_bytes());
    let path_start = rendered.find(" d=\"").expect("path d attribute");
    let path_data = &rendered[path_start..];
    assert!(!path_data.contains('C') && !path_data.contains('c'));
    assert!(path_data.contains('L') || path_data.contains('l'));
    assert!(
        path_data.contains('H')
            || path_data.contains('h')
            || path_data.contains('V')
            || path_data.contains('v')
    );
}

#[test]
fn default_render_uses_two_decimal_precision() {
    let path = VectorPath {
        color_id: 0,
        is_closed: true,
        segments: vec![
            cubic((1.126, 2.004), (3.1, 2.0), (4.2, 2.0), (5.254, 2.004)),
            cubic((5.254, 2.004), (5.254, 4.0), (5.254, 6.0), (1.126, 7.0)),
            cubic((1.126, 7.0), (1.126, 5.0), (1.126, 3.0), (1.126, 2.004)),
        ],
    };
    let svg = render_svg(&[path], &[ink()], 10, 10).expect("render_svg");
    assert!(svg.contains("1.13"), "expected 2-decimal rounding: {svg}");
    assert!(!svg.contains("1.126"), "unexpected 3-decimal output: {svg}");
}

fn rect_path(color_id: u8, x0: f64, y0: f64, x1: f64, y1: f64, ccw_hole: bool) -> VectorPath {
    let pts = if ccw_hole {
        [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    } else {
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    };
    VectorPath {
        color_id,
        is_closed: true,
        segments: vec![
            cubic(pts[0], pts[0], pts[1], pts[1]),
            cubic(pts[1], pts[1], pts[2], pts[2]),
            cubic(pts[2], pts[2], pts[3], pts[3]),
            cubic(pts[3], pts[3], pts[0], pts[0]),
        ],
    }
}

#[test]
fn signed_area_subtracts_holes_from_frame_underlay_check() {
    // 10x10 frame with 8x8 hole has net area 100 - 64 = 36 (< 50% of 100 canvas).
    let frame_outer = rect_path(0, 0.0, 0.0, 10.0, 10.0, false);
    let frame_hole = rect_path(0, 1.0, 1.0, 9.0, 9.0, true);
    let svg = render_svg(&[frame_outer, frame_hole], &[ink()], 10, 10).expect("render_svg");
    assert!(
        !svg.contains("<rect"),
        "hollow frame emitted full underlay: {svg}"
    );
}

#[test]
fn parent_containment_suppresses_filled_hole_while_keeping_empty_hole() {
    // Concentric ring (color 0: outer 0..10, inner hole 2..8, net area 64) +
    // solid child core (color 1: 2..8, area 36) -> hole must be suppressed for zero seam.
    let ring_outer = rect_path(0, 0.0, 0.0, 10.0, 10.0, false);
    let ring_hole = rect_path(0, 2.0, 2.0, 8.0, 8.0, true);
    let child_core = rect_path(1, 2.0, 2.0, 8.0, 8.0, false);
    let opts = RenderOptions {
        allow_underlay: false,
        ..Default::default()
    };
    let mut buf = Vec::new();
    write_svg_with_options(
        &mut buf,
        &[ring_outer.clone(), ring_hole.clone(), child_core],
        &[ink(), paper()],
        10,
        10,
        opts,
    )
    .unwrap();
    let filled_svg = String::from_utf8(buf).unwrap();
    assert_eq!(
        filled_svg.matches('M').count(),
        2,
        "filled inner hole should be suppressed: {filled_svg}"
    );

    // Empty transparent hole (e.g. 'O' letter) without child core must keep its hole subpath.
    let mut buf2 = Vec::new();
    write_svg_with_options(&mut buf2, &[ring_outer, ring_hole], &[ink()], 10, 10, opts).unwrap();
    let hollow_svg = String::from_utf8(buf2).unwrap();
    assert_eq!(
        hollow_svg.matches('M').count(),
        2,
        "empty transparent hole must be preserved: {hollow_svg}"
    );
}

#[test]
fn dominant_underlay_skips_redundant_background_path() {
    let bg = rect_path(0, 0.0, 0.0, 10.0, 10.0, false);
    let fg = rect_path(1, 3.0, 3.0, 7.0, 7.0, false);
    let svg = render_svg(&[bg, fg], &[paper(), ink()], 10, 10).expect("render should succeed");
    assert!(svg.contains("<rect width=\"10\" height=\"10\" fill=\"#ffffff\"/>"));
    assert_eq!(
        svg.matches("<path ").count(),
        1,
        "redundant background path should be omitted: {svg}"
    );
    assert!(svg.contains("fill=\"#000000\""));
}

#[test]
fn partially_filled_hole_exposing_background_is_preserved() {
    // Dominant white background (0): 0..100 with hole 10..90.
    // Black frame (1): 10..90 with large hole 20..80.
    // Gray child (2): covers 20..65 inside that hole, leaving 65..80 white (#ffffff).
    // Black frame's hole 20..80 MUST NOT be suppressed even though child touches most edges!
    let bg_outer = rect_path(0, 0.0, 0.0, 100.0, 100.0, false);
    let bg_hole = rect_path(0, 10.0, 10.0, 90.0, 90.0, true);
    let black_outer = rect_path(1, 10.0, 10.0, 90.0, 90.0, false);
    let black_hole = rect_path(1, 20.0, 20.0, 80.0, 80.0, true);
    let gray_partial = rect_path(2, 20.0, 20.0, 65.0, 80.0, false);
    let gray = ColorRgb {
        r: 128,
        g: 128,
        b: 128,
    };
    let svg = render_svg(
        &[bg_outer, bg_hole, black_outer, black_hole, gray_partial],
        &[paper(), ink(), gray],
        100,
        100,
    )
    .expect("render should succeed");

    // Extract black path and confirm it still has 2 subpaths (outer + inner hole).
    let black_tag_end = svg.find("fill=\"#000000\"").expect("black layer");
    let black_tag_start = svg[..black_tag_end]
        .rfind("<path ")
        .expect("black path start");
    let black_path = &svg[black_tag_start..black_tag_end];
    assert_eq!(
        black_path.matches('M').count(),
        2,
        "black hole exposing white underlay must be preserved: {black_path}"
    );
}
