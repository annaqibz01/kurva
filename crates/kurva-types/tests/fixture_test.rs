use kurva_types::{IndexedRaster, RawContour, SimplifiedPolyline};

#[test]
fn fixtures_deserialize_and_match_invariants() {
    let indexed: IndexedRaster =
        serde_json::from_str(include_str!("../../../fixtures/sample_indexed.json"))
            .expect("valid sample_indexed.json");
    assert_eq!(indexed.width, 8);
    assert_eq!(indexed.height, 8);
    assert_eq!(indexed.indices.len(), 64);
    assert_eq!(indexed.palette.len(), 2);

    let contours: Vec<RawContour> =
        serde_json::from_str(include_str!("../../../fixtures/sample_raw_contours.json"))
            .expect("valid sample_raw_contours.json");
    assert_eq!(contours.len(), 3);
    assert!(contours.iter().all(|c| !c.points.is_empty()));

    let polylines: Vec<SimplifiedPolyline> =
        serde_json::from_str(include_str!("../../../fixtures/sample_polylines.json"))
            .expect("valid sample_polylines.json");
    assert_eq!(polylines.len(), 3);
    assert!(polylines.iter().all(|p| p.is_closed && p.points.len() == 4));
}
