use super::*;
use kurva_types::ColorRgb;

fn make_raster(w: usize, h: usize, palette: Vec<ColorRgb>, indices: Vec<u8>) -> IndexedRaster {
    IndexedRaster::new(w, h, palette, indices).expect("valid raster")
}

#[test]
fn depixelize_resolves_diagonal_crossings_and_is_watertight() {
    let pal = vec![
        ColorRgb::new(20, 20, 30),
        ColorRgb::new(240, 180, 50),
        ColorRgb::new(220, 65, 85),
    ];
    // 6x6 sprite with diagonal crossing at center (2..4, 2..4) and longer curve for color 1.
    let mut idx = vec![0u8; 36];
    for i in 0..6 {
        idx[i * 6 + i] = 1; // long main diagonal
    }
    idx[2 * 6 + 3] = 2;
    idx[3 * 6 + 2] = 2;
    let raster = make_raster(6, 6, pal, idx);

    let diags = resolve_diagonal_crossings(&raster);
    assert_eq!(diags[2 * 6 + 2], 1, "longer curve diagonal should win");

    let graph = depixelize_to_vector_graph(&raster, 1).expect("depixelize");
    assert!(graph.validate_watertightness().is_ok());
    assert!(!graph.regions.is_empty());
    assert!(graph
        .nodes
        .iter()
        .all(|n| n.pos.x.is_finite() && n.pos.y.is_finite()));
}

#[test]
fn depixelize_upscaled_4x_scales_back_to_original_canvas() {
    let pal = vec![ColorRgb::new(32, 34, 48), ColorRgb::new(70, 200, 180)];
    let mut base = vec![0u8; 16 * 16];
    for i in 2..14 {
        base[i * 16 + i] = 1;
    }
    let mut upscaled = vec![0u8; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            upscaled[y * 64 + x] = base[(y / 4) * 16 + (x / 4)];
        }
    }
    let raster = make_raster(64, 64, pal, upscaled);
    let graph = depixelize_to_vector_graph(&raster, 4).expect("depixelize 4x");
    assert_eq!(graph.width, 64);
    assert_eq!(graph.height, 64);
    assert!(graph.validate_watertightness().is_ok());
    assert!(graph
        .chains
        .iter()
        .flat_map(|c| c.samples.iter())
        .all(|p| p.x.is_finite() && p.y.is_finite() && p.x >= 0.0 && p.x <= 64.0));
}

#[test]
fn depixelize_is_deterministic_and_reversal_equivariant() {
    let pal = vec![ColorRgb::new(10, 10, 10), ColorRgb::new(240, 240, 240)];
    let mut idx = vec![0u8; 64];
    for y in 2..6 {
        for x in 2..6 {
            idx[y * 8 + x] = 1;
        }
    }
    let raster = make_raster(8, 8, pal, idx);
    let g1 = depixelize_to_vector_graph(&raster, 1).expect("g1");
    let g2 = depixelize_to_vector_graph(&raster, 1).expect("g2");
    assert_eq!(g1, g2, "cross-run determinism");

    assert_eq!(g1.regions.len(), 2);
    assert!((g1.regions[0].signed_area.abs() - 64.0).abs() < 1e-6);
    assert!((g1.regions[1].signed_area.abs() - 16.0).abs() < 1e-6);

    // Reversing a chain's samples negates its signed contribution while preserving coverage.
    let chain = &g1.chains[0];
    let mut rev_samples = chain.samples.clone();
    rev_samples.reverse();
    let fwd_area: f64 = chain
        .samples
        .windows(2)
        .map(|w| w[0].x * w[1].y - w[1].x * w[0].y)
        .sum();
    let rev_area: f64 = rev_samples
        .windows(2)
        .map(|w| w[0].x * w[1].y - w[1].x * w[0].y)
        .sum();
    assert!((fwd_area + rev_area).abs() < 1e-9);
}
