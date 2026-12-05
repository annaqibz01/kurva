use kurva_svg::render_svg;
use kurva_types::{BezierSegment, IndexedRaster, SimplifiedPolyline, VectorPath};

#[test]
fn renders_valid_svg_from_sample_fixtures() {
    let raster: IndexedRaster =
        serde_json::from_str(include_str!("../../../fixtures/sample_indexed.json"))
            .expect("valid sample_indexed.json");
    let polylines: Vec<SimplifiedPolyline> =
        serde_json::from_str(include_str!("../../../fixtures/sample_polylines.json"))
            .expect("valid sample_polylines.json");

    let paths: Vec<VectorPath> = polylines
        .iter()
        .map(|poly| {
            let n = poly.points.len();
            let segments = (0..n)
                .map(|i| {
                    let a = poly.points[i];
                    let b = poly.points[(i + 1) % n];
                    BezierSegment {
                        p0: a,
                        p1: a,
                        p2: b,
                        p3: b,
                    }
                })
                .collect();
            VectorPath {
                color_id: poly.color_id,
                is_closed: poly.is_closed,
                segments,
            }
        })
        .collect();

    let svg = render_svg(&paths, &raster.palette, raster.width, raster.height)
        .expect("SVG render succeeds");
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("viewBox=\"0 0 8 8\""));
    assert!(svg.contains("<path"));
}
