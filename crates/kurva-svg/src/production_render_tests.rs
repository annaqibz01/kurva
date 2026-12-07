use kurva_types::{
    BezierSegment, ColorRgb, CurvePrimitive, DirectedChainRef, DrawStyle, FillStyle, GapFillerMode,
    GraphChain, GraphNode, GraphRegion, GroupByMode, Point2D, StackingMode, SvgExportOptions,
    VectorGraph,
};

use super::render_svg_graph_with_options;

fn line_seg(x0: f64, y0: f64, x1: f64, y1: f64) -> BezierSegment {
    BezierSegment {
        p0: Point2D::new(x0, y0),
        p1: Point2D::new(x0, y0),
        p2: Point2D::new(x1, y1),
        p3: Point2D::new(x1, y1),
    }
}

fn square_chain(
    id: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    left: Option<usize>,
    right: Option<usize>,
) -> GraphChain {
    GraphChain {
        id,
        start_node: id,
        end_node: id,
        samples: vec![
            Point2D::new(x0, y0),
            Point2D::new(x1, y0),
            Point2D::new(x1, y1),
            Point2D::new(x0, y1),
            Point2D::new(x0, y0),
        ],
        segments: vec![
            line_seg(x0, y0, x1, y0),
            line_seg(x1, y0, x1, y1),
            line_seg(x1, y1, x0, y1),
            line_seg(x0, y1, x0, y0),
        ],
        primitives: Vec::new(),
        left_region: left,
        right_region: right,
        is_corner_start: true,
        is_corner_end: true,
        stroke_width: None,
        inflection_indices: Vec::new(),
    }
}

fn nested_graph() -> VectorGraph {
    let red = ColorRgb::new(220, 40, 40);
    let blue = ColorRgb::new(40, 80, 220);
    VectorGraph {
        width: 100,
        height: 100,
        palette: vec![red, blue],
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(10.0, 10.0),
                valence: 2,
                is_canvas_edge: false,
                pinned: true,
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(30.0, 30.0),
                valence: 2,
                is_canvas_edge: false,
                pinned: true,
            },
        ],
        chains: vec![
            square_chain(0, 10.0, 10.0, 90.0, 90.0, Some(0), None),
            square_chain(1, 30.0, 30.0, 70.0, 70.0, Some(1), Some(0)),
        ],
        regions: vec![
            GraphRegion {
                id: 0,
                color: red,
                fill: FillStyle::Solid(red),
                outer: vec![DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                }],
                holes: Vec::new(),
                signed_area: 6400.0,
                parent_region: None,
                shape: None,
            },
            GraphRegion {
                id: 1,
                color: blue,
                fill: FillStyle::Solid(blue),
                outer: vec![DirectedChainRef {
                    chain_id: 1,
                    reversed: false,
                }],
                holes: Vec::new(),
                signed_area: 1600.0,
                parent_region: Some(0),
                shape: None,
            },
        ],
        upscale_factor: 1,
        bg_color: None,
        is_pixel_art: false,
        adaptive_mvc_lambda: None,
        estimated_qf: None,
    }
}

#[test]
fn cutout_mode_adds_opposite_wound_child_subpath() {
    let graph = nested_graph();
    let opts = SvgExportOptions {
        stacking: StackingMode::Cutout,
        gap_filler: GapFillerMode::Off,
        ..Default::default()
    };
    let svg = render_svg_graph_with_options(&graph, &opts).expect("cutout render");
    assert!(svg.contains("fill-rule=\"nonzero\""));
    // Region 0 has outer + child cutout => two 'Z' closings in its <path>
    let first_path = svg.split("<path ").nth(1).expect("first path");
    assert_eq!(first_path.matches('Z').count(), 2);
}

#[test]
fn gap_filler_emits_clip_path_and_non_scaling_stroke() {
    let graph = nested_graph();
    let opts = SvgExportOptions {
        gap_filler: GapFillerMode::Auto,
        ..Default::default()
    };
    let svg = render_svg_graph_with_options(&graph, &opts).expect("gap filler render");
    assert!(svg.contains("<clipPath id=\"gap-filler-clip\">"));
    assert!(svg.contains("<g id=\"gap-filler\" clip-path=\"url(#gap-filler-clip)\">"));
    assert!(svg.contains("vector-effect=\"non-scaling-stroke\""));
    assert!(svg.contains("stroke-width=\"1.75\""));
}

#[test]
fn native_arc_emission_and_degenerate_fallback() {
    let red = ColorRgb::new(200, 50, 50);
    let mut graph = VectorGraph {
        width: 100,
        height: 100,
        palette: vec![red],
        nodes: vec![GraphNode {
            id: 0,
            pos: Point2D::new(80.0, 50.0),
            valence: 2,
            is_canvas_edge: false,
            pinned: true,
        }],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 0,
            samples: vec![Point2D::new(80.0, 50.0), Point2D::new(20.0, 50.0)],
            segments: vec![line_seg(80.0, 50.0, 20.0, 50.0)],
            primitives: vec![CurvePrimitive::CircularArc {
                center: Point2D::new(50.0, 50.0),
                radius: 30.0,
                start_angle: 0.0,
                sweep_angle: std::f64::consts::TAU,
            }],
            left_region: Some(0),
            right_region: None,
            is_corner_start: false,
            is_corner_end: false,
            stroke_width: None,
            inflection_indices: Vec::new(),
        }],
        regions: vec![GraphRegion {
            id: 0,
            color: red,
            fill: FillStyle::Solid(red),
            outer: vec![DirectedChainRef {
                chain_id: 0,
                reversed: false,
            }],
            holes: Vec::new(),
            signed_area: 2827.0,
            parent_region: None,
            shape: None,
        }],
        upscale_factor: 1,
        bg_color: None,
        is_pixel_art: false,
        adaptive_mvc_lambda: None,
        estimated_qf: None,
    };
    let opts = SvgExportOptions {
        gap_filler: GapFillerMode::Off,
        ..Default::default()
    };
    let svg = render_svg_graph_with_options(&graph, &opts).expect("arc render");
    assert!(svg.contains(" A30.00,30.00 "));

    // Zero-radius arc falls back cleanly to segment emission
    graph.chains[0].primitives = vec![CurvePrimitive::CircularArc {
        center: Point2D::new(50.0, 50.0),
        radius: 0.0,
        start_angle: 0.0,
        sweep_angle: std::f64::consts::PI,
    }];
    let fallback_svg = render_svg_graph_with_options(&graph, &opts).expect("fallback render");
    assert!(!fallback_svg.contains(" A0.00"));
}

#[test]
fn group_by_wraps_regions_in_deterministic_groups() {
    let graph = nested_graph();
    for (mode, expected) in [
        (GroupByMode::Color, "id=\"color-dc2828\""),
        (GroupByMode::Parent, "id=\"region-0\""),
        (GroupByMode::Layer, "id=\"layer-1\""),
    ] {
        let opts = SvgExportOptions {
            gap_filler: GapFillerMode::Off,
            group_by: mode,
            ..Default::default()
        };
        let svg = render_svg_graph_with_options(&graph, &opts).expect("grouped render");
        assert!(svg.contains(expected), "missing {expected} for {mode:?}");
    }
}

#[test]
fn stroke_edges_emits_each_chain_exactly_once() {
    let graph = nested_graph();
    let opts = SvgExportOptions {
        draw_style: DrawStyle::StrokeEdges,
        ..Default::default()
    };
    let svg = render_svg_graph_with_options(&graph, &opts).expect("stroke edges");
    assert_eq!(svg.matches("<path ").count(), graph.chains.len());
    assert!(svg.contains("fill=\"none\""));
}
