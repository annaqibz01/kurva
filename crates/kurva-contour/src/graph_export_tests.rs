use super::*;
use kurva_types::ColorRgb;

fn make_t_junction_raster() -> IndexedRaster {
    let palette = vec![
        ColorRgb::new(255, 0, 0),
        ColorRgb::new(0, 255, 0),
        ColorRgb::new(0, 0, 255),
    ];
    // 4x4: top half is color 0; bottom-left is color 1; bottom-right is color 2.
    let mut indices = vec![0u8; 16];
    for y in 2..4 {
        for x in 0..2 {
            indices[y * 4 + x] = 1;
        }
        for x in 2..4 {
            indices[y * 4 + x] = 2;
        }
    }
    IndexedRaster::new(4, 4, palette, indices).expect("valid raster")
}

#[test]
fn t_junction_graph_is_watertight_and_unpins_interior_junctions() {
    let raster = make_t_junction_raster();
    let graph = extract_vector_graph(&raster).expect("extract graph");
    assert!(graph.validate_watertightness().is_ok());
    assert_eq!(graph.regions.len(), 3);

    let interior_junctions: Vec<_> = graph
        .nodes
        .iter()
        .filter(|n| n.valence >= 3 && !n.is_canvas_edge)
        .collect();
    assert!(!interior_junctions.is_empty());
    for j in interior_junctions {
        assert!(!j.pinned, "interior junction should not be pinned");
    }

    let shared_chains: Vec<_> = graph
        .chains
        .iter()
        .filter(|c| c.left_region.is_some() && c.right_region.is_some())
        .collect();
    assert_eq!(shared_chains.len(), 3);
}

#[test]
fn hole_and_island_containment_is_deterministic() {
    let palette = vec![ColorRgb::new(200, 100, 50), ColorRgb::new(10, 20, 30)];
    // 5x5 outer color 0, center 3x3 color 1, center 1x1 color 0
    let mut indices = vec![0u8; 25];
    for y in 1..4 {
        for x in 1..4 {
            indices[y * 5 + x] = 1;
        }
    }
    indices[2 * 5 + 2] = 0;
    let raster = IndexedRaster::new(5, 5, palette, indices).expect("valid raster");
    let g1 = extract_vector_graph(&raster).expect("g1");
    let g2 = extract_vector_graph(&raster).expect("g2");
    assert_eq!(g1, g2);
    assert!(g1.validate_watertightness().is_ok());
    assert!(g1.regions.iter().any(|r| !r.holes.is_empty()));
    assert!(g1.regions.iter().any(|r| r.parent_region.is_some()));
}
