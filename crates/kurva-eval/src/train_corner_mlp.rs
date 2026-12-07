//! Offline synthetic dataset generator and Adam trainer for the `kurva-poly`
//! `10 -> 24 -> 16 -> 3` int8-quantized corner classifier.

use std::f64::consts::PI;
use std::fmt::Write as _;

use kurva_poly::tiny_mlp_corner::extract_corner_features;
use kurva_types::Point2D;

use crate::mlp_optim::{eval_quantized, fmt_i8_array, train_3layer, Rng};

const SEED: u64 = 0x4B55_5256_4136_4101;
const SAMPLES_PER_CLASS: usize = 12_000;
const EPOCHS: usize = 60;

fn rot(p: Point2D<f64>, ang: f64) -> Point2D<f64> {
    let (s, c) = ang.sin_cos();
    Point2D::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

fn gen_sample(rng: &mut Rng, cls: usize) -> ([f32; 10], usize) {
    let base_rot = rng.range(0.0, 2.0 * PI);
    let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
    let jit = |r: &mut Rng, s: f64| Point2D::new(r.range(-s, s), r.range(-s, s));
    let pts: [Point2D<f64>; 5] = match cls {
        0 => {
            let (r, aspect, step) = (
                rng.range(8.0, 120.0),
                rng.range(0.6, 1.6),
                sign * rng.range(0.14, 0.55),
            );
            std::array::from_fn(|k| {
                let a = (k as f64 - 2.0) * step;
                let j = jit(rng, 0.06);
                rot(
                    Point2D::new(r * a.cos() + j.x, r * aspect * a.sin() + j.y),
                    base_rot,
                )
            })
        }
        1 => {
            let turn = sign * rng.range(15.0_f64.to_radians(), 165.0_f64.to_radians());
            let (li1, li2, lo1, lo2) = (
                rng.range(5.0, 45.0),
                rng.range(5.0, 45.0),
                rng.range(5.0, 45.0),
                rng.range(5.0, 45.0),
            );
            let (j1, j2, j3, j4) = (
                jit(rng, 0.08),
                jit(rng, 0.08),
                jit(rng, 0.08),
                jit(rng, 0.08),
            );
            let (s, c) = turn.sin_cos();
            [
                Point2D::new(-(li1 + li2) + j1.x, j1.y),
                Point2D::new(-li2 + j2.x, j2.y),
                Point2D::new(0.0, 0.0),
                Point2D::new(lo1 * c + j3.x, lo1 * s + j3.y),
                Point2D::new((lo1 + lo2) * c + j4.x, (lo1 + lo2) * s + j4.y),
            ]
            .map(|p| rot(p, base_rot))
        }
        _ => {
            let (r, step) = (rng.range(10.0, 90.0), sign * rng.range(0.18, 0.60));
            let cusp = sign * rng.range(0.0, 70.0_f64.to_radians());
            let (l1, l2) = (rng.range(6.0, 40.0), rng.range(6.0, 40.0));
            let pc = Point2D::new(r, 0.0);
            let (s, c) = (PI * 0.5 * sign + cusp).sin_cos();
            let (j1, j2) = (jit(rng, 0.07), jit(rng, 0.07));
            let mut raw = [
                Point2D::new(r * (-2.0 * step).cos(), r * (-2.0 * step).sin()),
                Point2D::new(r * (-step).cos(), r * (-step).sin()),
                pc,
                Point2D::new(pc.x + l1 * c + j1.x, pc.y + l1 * s + j1.y),
                Point2D::new(pc.x + (l1 + l2) * c + j2.x, pc.y + (l1 + l2) * s + j2.y),
            ];
            if rng.next_u64() & 1 == 1 {
                raw.reverse();
            }
            raw.map(|p| rot(p, base_rot))
        }
    };
    let avg_len = 0.5
        * ((pts[2].x - pts[1].x).hypot(pts[2].y - pts[1].y)
            + (pts[3].x - pts[2].x).hypot(pts[3].y - pts[2].y));
    let clear = (avg_len * rng.range(0.08, 0.25)).max(0.05);
    (
        extract_corner_features(pts[0], pts[1], pts[2], pts[3], pts[4], clear),
        cls,
    )
}

pub fn train_and_export() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng(SEED);
    let mut dataset = Vec::with_capacity(SAMPLES_PER_CLASS * 3);
    for cls in 0..3 {
        for _ in 0..SAMPLES_PER_CLASS {
            dataset.push(gen_sample(&mut rng, cls));
        }
    }
    for i in (1..dataset.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        dataset.swap(i, j);
    }
    let (train, val) = dataset.split_at((dataset.len() * 8) / 10);
    let (l1, l2, l3) = train_3layer::<10, 3>(&mut rng, train, EPOCHS);
    let val_acc = eval_quantized::<10, 3>(val, &l1, &l2, &l3);
    println!(
        "corner_mlp quantized val_acc = {:.2}% ({} samples)",
        val_acc * 100.0,
        val.len()
    );
    if val_acc < 0.93 {
        return Err(format!("corner validation accuracy {:.2}% < 93.0%", val_acc * 100.0).into());
    }
    let mut code = String::from(
        "//! Static int8-quantized weights for the PolyFit 3-way corner classifier (`10 -> 24 -> 16 -> 3`).\n\
         //! Generated offline by `kurva-eval --bin train_tiny_mlp -- --model corner`.\n\n",
    );
    let _ = writeln!(
        code,
        "pub(crate) const W1_SCALE: f32 = {:?};\npub(crate) const B1_SCALE: f32 = {:?};",
        l1.sw, l1.sb
    );
    let _ = writeln!(
        code,
        "pub(crate) const W2_SCALE: f32 = {:?};\npub(crate) const B2_SCALE: f32 = {:?};",
        l2.sw, l2.sb
    );
    let _ = writeln!(
        code,
        "pub(crate) const W3_SCALE: f32 = {:?};\npub(crate) const B3_SCALE: f32 = {:?};\n",
        l3.sw, l3.sb
    );
    fmt_i8_array(&mut code, "W1", &l1.w);
    fmt_i8_array(&mut code, "B1", &l1.b);
    fmt_i8_array(&mut code, "W2", &l2.w);
    fmt_i8_array(&mut code, "B2", &l2.b);
    fmt_i8_array(&mut code, "W3", &l3.w);
    fmt_i8_array(&mut code, "B3", &l3.b);
    std::fs::write("crates/kurva-poly/src/tiny_mlp_corner_weights.rs", code)?;
    Ok(())
}
