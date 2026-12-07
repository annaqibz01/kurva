use kurva_types::{GraphChain, GraphNode, Point2D};

use crate::polyfit_dp::polyfit_simplify_chain;

#[test]
fn s_curve_inflection_anchor_detected_and_reversal_equivariant() {
    let raw: Vec<Point2D<f64>> = (0..=16)
        .map(|i| {
            let t = i as f64 / 16.0;
            let x = t * 40.0;
            let y = 12.0 * (std::f64::consts::TAU * t).sin();
            Point2D::new(x, y)
        })
        .collect();
    let nodes = vec![
        GraphNode {
            id: 0,
            pos: raw[0],
            valence: 2,
            ..Default::default()
        },
        GraphNode {
            id: 1,
            pos: raw[raw.len() - 1],
            valence: 2,
            ..Default::default()
        },
    ];
    let chain = GraphChain {
        id: 0,
        start_node: 0,
        end_node: 1,
        samples: raw.clone(),
        ..Default::default()
    };
    let fwd = polyfit_simplify_chain(&raw, 0.25, 0.01, &nodes, &chain, 80.0);
    assert!(
        !fwd.inflection_indices.is_empty(),
        "S-curve should emit at least one InflectionAnchor index"
    );

    let rev_raw: Vec<Point2D<f64>> = raw.iter().copied().rev().collect();
    let rev_chain = GraphChain {
        id: 0,
        start_node: 1,
        end_node: 0,
        samples: rev_raw.clone(),
        ..Default::default()
    };
    let rev = polyfit_simplify_chain(&rev_raw, 0.25, 0.01, &nodes, &rev_chain, 80.0);
    let m = fwd.samples.len();
    let mut expected_rev: Vec<usize> = fwd.inflection_indices.iter().map(|&i| m - 1 - i).collect();
    expected_rev.sort_unstable();
    assert_eq!(rev.inflection_indices, expected_rev);
}
