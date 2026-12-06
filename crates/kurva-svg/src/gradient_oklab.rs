//! Perceptual Oklab-to-sRGB midpoint stop synthesis for SVG gradient emission.

use kurva_types::ColorRgb;

pub(crate) fn expand_oklab_stops(stops: &[(f64, ColorRgb)]) -> Vec<(f64, ColorRgb)> {
    if stops.len() != 2 || stops[0].1 == stops[1].1 {
        return stops.to_vec();
    }
    let (o0, c0) = stops[0];
    let (o1, c1) = stops[1];
    let l0 = srgb_to_oklab(c0);
    let l1 = srgb_to_oklab(c1);
    [0.0, 0.25, 0.5, 0.75, 1.0]
        .into_iter()
        .map(|t| {
            let off = o0 + (o1 - o0) * t;
            let lab = [
                l0[0] + (l1[0] - l0[0]) * t,
                l0[1] + (l1[1] - l0[1]) * t,
                l0[2] + (l1[2] - l0[2]) * t,
            ];
            (off, oklab_to_srgb(lab))
        })
        .collect()
}

pub(crate) fn srgb_to_oklab(c: ColorRgb) -> [f64; 3] {
    let lin = |u: u8| {
        let s = f64::from(u) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let (r, g, b) = (lin(c.r), lin(c.g), lin(c.b));
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn oklab_to_srgb(lab: [f64; 3]) -> ColorRgb {
    let [l, a, b] = lab;
    let l_ = (l + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m_ = (l - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let s_ = (l - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    let enc = |v: f64| {
        let c = v.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    ColorRgb::new(
        enc(4.076_741_7 * l_ - 3.307_711_6 * m_ + 0.230_969_94 * s_),
        enc(-1.268_438 * l_ + 2.609_757_4 * m_ - 0.341_319_38 * s_),
        enc(-0.004_196_086_3 * l_ - 0.703_418_6 * m_ + 1.707_614_7 * s_),
    )
}
