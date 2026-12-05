use kurva_poly::simplify_contours;
use kurva_types::RawContour;

#[test]
fn simplifies_sample_raw_contours_fixture_preserving_corners() {
    let contours: Vec<RawContour> =
        serde_json::from_str(include_str!("../../../fixtures/sample_raw_contours.json"))
            .expect("valid sample_raw_contours.json");

    let simplified = simplify_contours(&contours, 0.5, 135.0).expect("simplification succeeds");
    assert_eq!(simplified.len(), 3);
    for poly in &simplified {
        assert!(poly.is_closed);
        assert_eq!(poly.points.len(), 4);
        assert_eq!(poly.corner_indices.len(), 4);
    }
}
