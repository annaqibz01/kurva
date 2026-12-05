use kurva_contour::extract_contours;
use kurva_types::IndexedRaster;

#[test]
fn extracts_watertight_contours_from_sample_indexed_fixture() {
    let raster: IndexedRaster =
        serde_json::from_str(include_str!("../../../fixtures/sample_indexed.json"))
            .expect("valid sample_indexed.json");

    let contours = extract_contours(&raster).expect("contour extraction succeeds");
    assert_eq!(contours.len(), 3);
    assert_eq!(contours.iter().filter(|c| c.is_hole).count(), 1);
    assert_eq!(contours.iter().filter(|c| !c.is_hole).count(), 2);
}
