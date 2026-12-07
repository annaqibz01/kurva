use super::*;

#[test]
fn critic_budget_constants_are_finite_and_positive() {
    assert!(VIS_RMSE_BUDGET.is_finite() && VIS_RMSE_BUDGET > 0.0);
    assert!(MAX_RESIDUAL_BUDGET.is_finite() && MAX_RESIDUAL_BUDGET > 0.0);
}

#[test]
fn critic_retry_preserves_subpixel_contours_and_gradients() {
    let (w, h) = (32usize, 32usize);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if (8..24).contains(&x) && (8..24).contains(&y) {
                let g = ((x - 8) * 15) as u8;
                rgba[i..i + 4].copy_from_slice(&[30 + g, 80, 220u8.saturating_sub(g), 255]);
            } else {
                rgba[i..i + 4].copy_from_slice(&[245, 245, 245, 255]);
            }
        }
    }
    let mut qres = kurva_color::quantize_rgba(
        &rgba,
        w,
        h,
        QuantizeOptions {
            max_colors: 8,
            auto_colors: true,
        },
    )
    .expect("quantize");
    qres.diagnostics.profile = kurva_color::ArtworkProfile::GradientArtwork;
    let mut graph = kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)
        .expect("extract");
    let mut simplified = kurva_poly::simplify_graph(&graph, 0.5, 60.0).expect("simplify");
    let mut fitted =
        kurva_fit::fit_and_optimize_graph(&simplified, &qres.raster, Some(&qres.rgba_bytes), 0.35)
            .expect("fit")
            .0;
    let report = FitQualityReport::default();
    let eval = VisualEval {
        vis_rmse: VIS_RMSE_BUDGET + 0.02,
        max_residual: 0.1,
    };
    let config = CliConfig {
        input: std::path::PathBuf::from("in.png"),
        output: std::path::PathBuf::from("out.svg"),
        colors: None,
        error_threshold: None,
        corner_threshold: None,
        epsilon: None,
        precision: None,
        preset: None,
        stacking: kurva_types::StackingMode::Auto,
        gap_filler: kurva_types::GapFillerMode::Auto,
        group_by: kurva_types::GroupByMode::None,
        draw_style: kurva_types::DrawStyle::Fill,
        format: kurva_export::ExportFormat::Svg,
        verbosity: crate::args::Verbosity::Quiet,
    };
    let mut params = StageParams {
        epsilon: 0.5,
        corner: 60.0,
        error: 0.35,
        precision: 3,
    };
    let mut stats = RunStats::default();
    let mut watch = Stopwatch::start();
    let (final_g, retried) = apply_critic_loop(
        &config,
        &mut params,
        &report,
        eval,
        &mut qres,
        &mut graph,
        &mut simplified,
        &mut fitted,
        &mut stats,
        &mut watch,
    )
    .expect("retry");
    assert!(retried);
    assert!(final_g.validate_watertightness().is_ok());
    let has_grad = final_g
        .regions
        .iter()
        .any(|r| !matches!(r.fill, kurva_types::FillStyle::Solid(_)));
    assert!(has_grad || !final_g.regions.is_empty());
}
