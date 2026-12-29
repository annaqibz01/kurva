//! Contract tests verifying additive IR compatibility with workspace JSON fixtures.

use kurva_types::{IndexedRaster, TRANSPARENT_INDEX};

#[test]
fn sample_indexed_fixture_roundtrips() {
    let raw = include_str!("../../../fixtures/sample_indexed.json");
    let raster: IndexedRaster = serde_json::from_str(raw).expect("valid sample_indexed.json");

    assert_eq!(raster.width, 8);
    assert_eq!(raster.height, 8);
    assert_eq!(raster.palette.len(), 2);
    assert_eq!(raster.indices.len(), 64);
    assert!(raster.alpha_map.is_empty());
    assert!(raster.translucent_mask.is_empty());
    assert!(raster.translucent_rgb.is_empty());
    assert!(raster.unmix_samples.is_empty());
    assert!(raster.gradient_candidates.is_empty());
    assert!(raster.diagnostics.is_none());
    assert!(raster.validate().is_ok());

    let encoded = serde_json::to_string(&raster).expect("serialize");
    let decoded: IndexedRaster = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(raster, decoded);
}

#[test]
fn validate_accepts_transparent_index() {
    let raster = IndexedRaster {
        width: 2,
        height: 2,
        palette: vec![kurva_types::ColorRgb::new(10, 20, 30)],
        indices: vec![0, TRANSPARENT_INDEX, TRANSPARENT_INDEX, 0],
        alpha_map: vec![255, 0, 0, 200],
        translucent_mask: Vec::new(),
        translucent_rgb: Vec::new(),
        unmix_samples: Vec::new(),
        gradient_candidates: Vec::new(),
        diagnostics: None,
    };
    assert!(raster.validate().is_ok());
}
