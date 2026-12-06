use super::*;
use kurva_types::{
    BezierSegment, DirectedChainRef, FillStyle, GraphChain, GraphNode, GraphRegion, Point2D,
};

fn sample_two_region_graph() -> VectorGraph {
    let c0 = ColorRgb::new(255, 0, 0);
    let c1 = ColorRgb::new(0, 0, 255);
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: Point2D::new(0.0, 0.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
        GraphNode {
            id: 1,
            pos: Point2D::new(5.0, 0.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
        GraphNode {
            id: 2,
            pos: Point2D::new(5.0, 10.0),
            valence: 3,
            is_canvas_edge: true,
            pinned: true,
        },
    ];
    let chains = vec![
        GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![Point2D::new(0.0, 0.0), Point2D::new(5.0, 0.0)],
            left_region: Some(0),
            right_region: None,
            ..Default::default()
        },
        GraphChain {
            id: 1,
            start_node: 1,
            end_node: 2,
            samples: vec![Point2D::new(5.0, 0.0), Point2D::new(5.0, 10.0)],
            segments: vec![BezierSegment {
                p0: Point2D::new(5.0, 0.0),
                p1: Point2D::new(5.0, 3.0),
                p2: Point2D::new(5.0, 7.0),
                p3: Point2D::new(5.0, 10.0),
            }],
            left_region: Some(0),
            right_region: Some(1),
            ..Default::default()
        },
        GraphChain {
            id: 2,
            start_node: 2,
            end_node: 0,
            samples: vec![
                Point2D::new(5.0, 10.0),
                Point2D::new(0.0, 10.0),
                Point2D::new(0.0, 0.0),
            ],
            left_region: Some(0),
            right_region: None,
            ..Default::default()
        },
        GraphChain {
            id: 3,
            start_node: 1,
            end_node: 2,
            samples: vec![
                Point2D::new(5.0, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(5.0, 10.0),
            ],
            left_region: Some(1),
            right_region: None,
            ..Default::default()
        },
    ];
    let regions = vec![
        GraphRegion {
            id: 0,
            color: c0,
            fill: FillStyle::Solid(c0),
            outer: vec![
                DirectedChainRef {
                    chain_id: 0,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 1,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 2,
                    reversed: false,
                },
            ],
            signed_area: 50.0,
            ..Default::default()
        },
        GraphRegion {
            id: 1,
            color: c1,
            fill: FillStyle::Solid(c1),
            outer: vec![
                DirectedChainRef {
                    chain_id: 3,
                    reversed: false,
                },
                DirectedChainRef {
                    chain_id: 1,
                    reversed: true,
                },
            ],
            signed_area: 50.0,
            ..Default::default()
        },
    ];
    VectorGraph {
        width: 10,
        height: 10,
        palette: vec![c0, c1],
        nodes,
        chains,
        regions,
        ..Default::default()
    }
}

#[test]
fn render_svg_graph_is_deterministic_and_valid() {
    let g = sample_two_region_graph();
    let svg1 = render_svg_graph(&g).expect("render 1");
    let svg2 = render_svg_graph_with_precision(&g, 100).expect("render 2");
    assert_eq!(svg1, svg2);
    assert!(svg1.starts_with("<svg "));
    assert!(svg1.contains("#ff0000"));
    assert!(svg1.contains("#0000ff"));
}

#[test]
fn render_svg_graph_rejects_empty_canvas() {
    let g = VectorGraph::default();
    assert!(render_svg_graph(&g).is_err());
}

#[test]
fn render_svg_graph_underlay_opaque_vs_partial() {
    let g = sample_two_region_graph();
    let svg_opaque = render_svg_graph(&g).expect("opaque");
    assert!(
        svg_opaque.contains("<rect "),
        "expected opaque underlay rect"
    );

    let mut partial = g.clone();
    partial.width = 40;
    partial.height = 40;
    let svg_partial = render_svg_graph(&partial).expect("partial");
    assert!(
        !svg_partial.contains("<rect "),
        "unexpected underlay rect on partial/transparent canvas"
    );
}

#[test]
fn renders_open_stroke_chains_with_background_rect() {
    let ink = ColorRgb::new(28, 30, 34);
    let bg = ColorRgb::new(240, 240, 236);
    let g = VectorGraph {
        width: 32,
        height: 32,
        palette: vec![bg, ink],
        nodes: vec![
            GraphNode {
                id: 0,
                pos: Point2D::new(2.0, 2.0),
                valence: 1,
                ..Default::default()
            },
            GraphNode {
                id: 1,
                pos: Point2D::new(30.0, 30.0),
                valence: 1,
                ..Default::default()
            },
        ],
        chains: vec![GraphChain {
            id: 0,
            start_node: 0,
            end_node: 1,
            samples: vec![Point2D::new(2.0, 2.0), Point2D::new(30.0, 30.0)],
            stroke_width: Some(1.75),
            ..Default::default()
        }],
        regions: Vec::new(),
        bg_color: Some(bg),
        ..Default::default()
    };
    let svg = render_svg_graph(&g).expect("stroke svg");
    assert!(svg.contains("<rect width=\"32\" height=\"32\" fill=\"#f0f0ec\"/>"));
    assert!(svg.contains("fill=\"none\" stroke=\"#1c1e22\""));
    assert!(svg.contains("stroke-width=\"1.75\""));
    assert!(svg.contains("stroke-linecap=\"round\""));
}

#[test]
fn renders_linear_and_radial_gradient_defs() {
    let mut g = sample_two_region_graph();
    g.regions[0].fill = FillStyle::LinearGradient {
        start: Point2D::new(0.0, 0.0),
        end: Point2D::new(20.0, 0.0),
        stops: vec![
            (0.0, ColorRgb::new(10, 20, 30)),
            (1.0, ColorRgb::new(200, 210, 220)),
        ],
        opacity: 1.0,
    };
    g.regions[1].fill = FillStyle::RadialGradient {
        center: Point2D::new(10.0, 10.0),
        radius: 8.0,
        stops: vec![
            (0.0, ColorRgb::new(255, 0, 0)),
            (1.0, ColorRgb::new(0, 0, 255)),
        ],
        opacity: 1.0,
    };
    let svg = render_svg_graph(&g).expect("gradient svg");
    assert!(svg.contains("<defs>"));
    assert!(svg.contains("<linearGradient id=\"g"));
    assert!(svg.contains("<radialGradient id=\"g"));
    assert!(svg.contains("offset=\"0.250\""));
    assert!(svg.contains("offset=\"0.500\""));
    assert!(svg.contains("offset=\"0.750\""));
    assert!(svg.contains("fill=\"url(#g0)\""));
    assert!(svg.contains("fill=\"url(#g1)\""));
}
