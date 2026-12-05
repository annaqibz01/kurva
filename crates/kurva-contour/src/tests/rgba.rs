use super::super::{extract_contours_with_rgba, ContourError, EXTERIOR_COLOR};
use kurva_types::{ColorRgb, IndexedRaster};

#[test]
fn rgba_transparent_ring_preserves_hollow_hole_and_alpha_subpixel_shift() -> Result<(), ContourError>
{
    let (w, h) = (10, 10);
    let palette = vec![ColorRgb::new(15, 25, 45)];
    let mut indices = vec![EXTERIOR_COLOR; w * h];
    let mut rgba = vec![0_u8; w * h * 4];

    for y in 2..8 {
        for x in 2..8 {
            let is_hole = (4..6).contains(&x) && (4..6).contains(&y);
            if !is_hole {
                indices[y * w + x] = 0;
                let base = (y * w + x) * 4;
                rgba[base] = 15;
                rgba[base + 1] = 25;
                rgba[base + 2] = 45;
                // Give top edge partial alpha to trigger subpixel localization.
                rgba[base + 3] = if y == 2 { 180 } else { 255 };
            }
        }
    }

    let raster = IndexedRaster::new(w, h, palette, indices)
        .ok_or_else(|| ContourError::Topology("invalid test raster".into()))?;
    let contours = extract_contours_with_rgba(&raster, &rgba)?;

    assert_eq!(
        contours.len(),
        2,
        "expected 1 outer shell and 1 transparent inner hole"
    );
    assert_eq!(contours.iter().filter(|c| !c.is_hole).count(), 1);
    assert_eq!(contours.iter().filter(|c| c.is_hole).count(), 1);

    let has_subpixel = contours.iter().any(|c| {
        c.points
            .iter()
            .any(|p| (p.x - p.x.round()).abs() > 1.0e-3 || (p.y - p.y.round()).abs() > 1.0e-3)
    });
    assert!(
        has_subpixel,
        "expected alpha-guided subpixel displacement on transparent boundary"
    );
    Ok(())
}

#[test]
fn rgba_length_mismatch_returns_inconsistent_raster() {
    let palette = vec![ColorRgb::new(0, 0, 0)];
    let raster = IndexedRaster::new(2, 2, palette, vec![0; 4]).expect("valid raster");
    let bad_rgba = vec![0_u8; 4 * 4 - 1];
    assert!(matches!(
        extract_contours_with_rgba(&raster, &bad_rgba),
        Err(ContourError::InconsistentRaster {
            expected: 16,
            actual: 15
        })
    ));
}
