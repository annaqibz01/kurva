//! Phase 1.3 unit tests: 3-color barycentric simplex unmixing & Mumford-Shah gradients.

use kurva_types::{ColorRgb, FillStyle};

use crate::mumford_shah::{detect_1d_ms_stops, fit_mumford_shah_gradient};
use crate::oklab;
use crate::unmix_simplex::{solve_barycentric_3, unmix_ternary_simplex};

#[test]
fn barycentric_simplex_recovers_exact_3way_t_junction_weights() {
    let a = [1.0_f32, 0.0, 0.0];
    let b = [0.0_f32, 1.0, 0.0];
    let d = [0.0_f32, 0.0, 1.0];
    let c = [0.6_f32, 0.25, 0.15];
    let (w, res_sq) = solve_barycentric_3(c, a, b, d);
    assert!((w[0] - 0.6).abs() < 1e-5);
    assert!((w[1] - 0.25).abs() < 1e-5);
    assert!((w[2] - 0.15).abs() < 1e-5);
    assert!(res_sq < 1e-10);

    let pal = vec![a, b, d];
    let c_lab = oklab::from_srgb(ColorRgb::new(153, 64, 38));
    let chosen = unmix_ternary_simplex(c, c_lab, &[0, 1, 2], &pal, &[c_lab]);
    assert_eq!(chosen, Some(0));
}

#[test]
fn mumford_shah_places_multistop_linear_and_radial_gradients() {
    let profile: Vec<(f64, [f32; 3])> = (0..=32)
        .map(|i| {
            let t = i as f64 / 32.0;
            let rgb = if t <= 0.5 {
                let u = t * 2.0;
                ColorRgb::new((255.0 * (1.0 - u)) as u8, (255.0 * u) as u8, 0)
            } else {
                let u = (t - 0.5) * 2.0;
                ColorRgb::new(0, (255.0 * (1.0 - u)) as u8, (255.0 * u) as u8)
            };
            (t, oklab::from_srgb(rgb))
        })
        .collect();
    let stops = detect_1d_ms_stops(&profile, 0.0002, 5);
    assert!(stops.len() >= 3, "expected >= 3 stops, got {}", stops.len());

    let mut pts = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let t = x as f64 / 15.0;
            let lab = if t <= 0.5 {
                let u = t * 2.0;
                oklab::from_srgb(ColorRgb::new(
                    (255.0 * (1.0 - u)) as u8,
                    (255.0 * u) as u8,
                    0,
                ))
            } else {
                let u = (t - 0.5) * 2.0;
                oklab::from_srgb(ColorRgb::new(
                    0,
                    (255.0 * (1.0 - u)) as u8,
                    (255.0 * u) as u8,
                ))
            };
            pts.push((x as f64 + 0.5, y as f64 + 0.5, lab));
        }
    }
    let fill = fit_mumford_shah_gradient(&pts).expect("multistop gradient");
    match fill {
        FillStyle::LinearGradient { stops, .. } | FillStyle::RadialGradient { stops, .. } => {
            assert!(stops.len() >= 2);
        }
        FillStyle::Solid(_) => panic!("expected gradient fill"),
    }
}
