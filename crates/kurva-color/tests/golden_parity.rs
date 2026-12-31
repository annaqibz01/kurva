//! Bit-identical golden checksum regression tests recorded from `main` (`4e1e29d`).

use std::path::Path;

use kurva_color::config::ColorConfig;
use kurva_color::corpus::generate_corpus;
use kurva_color::process_rgba;
use kurva_types::IndexedRaster;

fn fnv1a_bytes(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn hash_raster(r: &IndexedRaster) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_bytes(&mut h, &r.width.to_le_bytes());
    fnv1a_bytes(&mut h, &r.height.to_le_bytes());
    fnv1a_bytes(&mut h, &(r.palette.len() as u64).to_le_bytes());
    for c in &r.palette {
        fnv1a_bytes(&mut h, &[c.r, c.g, c.b]);
    }
    fnv1a_bytes(&mut h, &r.indices);
    fnv1a_bytes(&mut h, &r.alpha_map);
    for &m in &r.translucent_mask {
        fnv1a_bytes(&mut h, &[m as u8]);
    }
    for c in &r.translucent_rgb {
        fnv1a_bytes(&mut h, &[c.r, c.g, c.b]);
    }
    fnv1a_bytes(&mut h, &(r.unmix_samples.len() as u64).to_le_bytes());
    for s in &r.unmix_samples {
        fnv1a_bytes(&mut h, &s.x.to_le_bytes());
        fnv1a_bytes(&mut h, &s.y.to_le_bytes());
        fnv1a_bytes(&mut h, &[s.primary, s.secondary]);
        fnv1a_bytes(&mut h, &s.w_primary.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &s.w_secondary.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &s.residual.to_bits().to_le_bytes());
    }
    fnv1a_bytes(&mut h, &(r.gradient_candidates.len() as u64).to_le_bytes());
    for g in &r.gradient_candidates {
        fnv1a_bytes(&mut h, &g.region_id.to_le_bytes());
        for v in g.bbox {
            fnv1a_bytes(&mut h, &v.to_le_bytes());
        }
        fnv1a_bytes(&mut h, &g.r_squared.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &[g.start_rgb.r, g.start_rgb.g, g.start_rgb.b]);
        fnv1a_bytes(&mut h, &[g.end_rgb.r, g.end_rgb.g, g.end_rgb.b]);
    }
    if let Some(d) = &r.diagnostics {
        fnv1a_bytes(&mut h, &d.jpeg_block_score.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &d.ringing_score.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &d.aa_edge_ratio.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &d.unique_color_ratio.to_bits().to_le_bytes());
        fnv1a_bytes(&mut h, &[d.has_transparency as u8, d.denoise_applied as u8]);
    }
    h
}

#[test]
fn golden_parity_real_fixtures() {
    let cfg = ColorConfig::default();
    let cases = [
        (
            "../../fixtures/real/logo_dignity_studio.jpg",
            0x443a_554b_c006_9f52u64,
        ),
        (
            "../../fixtures/real/1798060646820.jpg",
            0x95cb_207c_6156_2a80u64,
        ),
    ];
    for (rel, expected) in cases {
        let img = image::open(Path::new(rel)).expect("open").to_rgba8();
        let raster = process_rgba(&img, &cfg).expect("process");
        let got = hash_raster(&raster);
        assert_eq!(
            got, expected,
            "{rel}: got 0x{got:016x}, expected 0x{expected:016x}"
        );
    }
}

#[test]
fn golden_parity_synthetic_corpus() {
    let cfg = ColorConfig::default();
    let expected: [(&str, u64); 14] = [
        ("01_clean_logo_png", 0x6784_c81c_d455_318e),
        ("02_logo_jpeg_q15", 0x064a_259f_df05_d3c4),
        ("03_logo_jpeg_q30", 0xebb2_8fc5_bc8a_e85f),
        ("04_logo_jpeg_q50", 0x9f7a_bb5d_0764_d0aa),
        ("05_logo_aa_png", 0xd0f3_e837_271e_2159),
        ("06_logo_aa_jpeg_q25", 0x2bfa_2d6e_b6e2_534e),
        ("07_rgba_transparent_shadow", 0x6e41_7f06_eb23_9e29),
        ("08_thin_strokes", 0xdcd6_9fd0_7916_48ad),
        ("09_smooth_gradient", 0x8ebc_2955_0e2f_7de9),
        // Intentionally updated when Auto mode learned local continuous-tone photo tiles.
        ("10_synthetic_photo_png", 0x1bdf_f81e_e2f0_962f),
        ("11_synthetic_photo_jpeg_q20", 0xa0b4_cb78_cd17_0825),
        ("12_logo_jpeg_q10", 0x7d28_e1e1_9013_ac25),
        ("13_multicolor_logo_q20", 0x39b1_ba1c_fa1f_e5f0),
        ("14_thin_curves_q25", 0x7928_29c2_3980_24c0),
    ];

    let corpus = generate_corpus().expect("corpus");
    assert_eq!(corpus.len(), expected.len());
    for (sample, (name, exp)) in corpus.iter().zip(expected.iter()) {
        assert_eq!(sample.name, *name);
        let raster = process_rgba(&sample.image, &cfg).expect("process");
        let got = hash_raster(&raster);
        assert_eq!(got, *exp, "{name}: got 0x{got:016x}, expected 0x{exp:016x}");
    }
}
