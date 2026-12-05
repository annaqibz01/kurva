use kurva_fit::fit_polylines;
use kurva_types::SimplifiedPolyline;

#[test]
fn fits_sample_polylines_fixture_into_closed_bezier_paths() {
    let polylines: Vec<SimplifiedPolyline> =
        serde_json::from_str(include_str!("../../../fixtures/sample_polylines.json"))
            .expect("valid sample_polylines.json");

    let paths = fit_polylines(&polylines, 0.5).expect("curve fitting succeeds");
    assert_eq!(paths.len(), 3);
    for path in &paths {
        assert!(path.is_closed);
        assert_eq!(path.segments.len(), 4);
        let first = path.segments.first().expect("non-empty segments");
        let last = path.segments.last().expect("non-empty segments");
        assert!((first.p0.x - last.p3.x).abs() < 1e-9);
        assert!((first.p0.y - last.p3.y).abs() < 1e-9);
    }
}
