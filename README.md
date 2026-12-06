# kurva

High-performance, modular raster-to-vector engine written in 100% safe Rust, engineered for sharp cusp preservation, perceptual anti-aliasing unmixing, full alpha transparency, algebraic circle/arc fitting, and gapless topological SVG generation.

`kurva` converts PNG and JPEG artwork (RGB and RGBA) into compact, production-grade SVG documents. Rather than tracing jagged pixel staircases or generating hazy anti-aliasing halos, it models boundaries across the full pipeline from Oklab color unmixing through constrained Bezier + circle fitting and fixed-point SVG grammar optimization.

## Release Status: v1.1.0 (Production Release)

`kurva` v1.1.0 graduates from the v0.1.0 MVP into a standalone CLI and modular Rust workspace with:

- **Default Auto Mode**: Automatic artwork profiling (`CrispLogoText`, `NoisyJpegLogo`, `DetailedIllustration`, `PixelSharp`), perceptual `Auto-K` palette discovery, and self-tuned geometry parameters.
- **RGBA Transparency & De-Matting**: Full alpha channel preservation (`TRANSPARENT_INDEX`), alpha-coverage subpixel boundaries, dark-matte un-premultiplication, and automatic suppression of full-canvas background underlays on transparent artwork.
- **Anti-Aliasing Unmixing & Typography Protection**: Precomputed Oklab lookup tables, conditional 8x8 JPEG ringing smoothing, multi-pass dual linear-RGB/sRGB unmixing, spatial-collinear halo pruning, and protection guards for 1-px glyph stems, punctuation micro-dots, and inner letter counters.
- **Algebraic Circle/Arc Fitting & Curve-Preserving Simplification**: $O(n)$ spatial-hash clearance fields, coherent curved-arc DP preservation, triple-junction locks, radial Kasa verification, and exact straight-run + algebraic circle/arc + variational PDAS/Gauss-Newton cubic Bezier fitting.
- **Topological SVG Output & Closed-Loop Refinement**: Parent-before-child hole suppression (eliminating occluded inner cutout subpaths), signed-area layer ordering, fixed-point coordinate lattices, narrow-band raster boundary refinement, and bounded 1-retry critic feedback.
- **Pure Safe Rust**: Zero `unsafe` blocks, zero C/C++ bindings, typed `thiserror` diagnostics, and deterministic cross-platform behavior across Linux, Windows, and macOS.

## Architecture & Pipeline

The workspace forms a strictly acyclic library DAG rooted at `kurva-types`. Each processing stage runs standalone against typed intermediate representations and JSON boundary fixtures (`fixtures/`), while `kurva-cli` orchestrates Auto Mode telemetry, narrow-band raster refinement, and bounded critic retries.

```text
[Input Image: PNG / JPEG (RGB / RGBA)]
          |
          v
+-------------------------------------------------------------------+
| 1. kurva-color                                                    |
|    Oklab LUT, conditional JPEG denoise, stroke & valley guards,   |
|    Auto-K discovery, dual linear/sRGB AA unmixing, halo pruning   |
+---------------------------------+---------------------------------+
                                  | QuantizedResult (IndexedRaster + AutoTuning)
                                  v
+-------------------------------------------------------------------+
| 2. kurva-contour                                                  |
|    KARST-v2 watertight cell complex, saddle resolution,           |
|    corridor-guarded linear-RGB & alpha subpixel localization      |
+---------------------------------+---------------------------------+
                                  | Vec<RawContour>
                                  v
+-------------------------------------------------------------------+
| 3. kurva-poly                                                     |
|    AEGIS-v2 O(n) spatial-hash clearance, curve-preserving DP,     |
|    radial Kasa circle check, G0 cusp & triple-junction locking    |
+---------------------------------+---------------------------------+
                                  | Vec<SimplifiedPolyline>
                                  v
+-------------------------------------------------------------------+
| 4. kurva-fit <---- [Bounded 1-Retry Critic Loop via kurva-cli]    |
|    ORPHEUS-v2 straight + algebraic circle/arc + PDAS cubic Bezier |
|    + FitQualityReport + narrow-band raster coverage refinement    |
+---------------------------------+---------------------------------+
                                  | Vec<VectorPath>
                                  v
+-------------------------------------------------------------------+
| 5. kurva-svg                                                      |
|    ALTO-v3 fixed-point lattice, parent-containment hole pruning,  |
|    signed-area underlay check, byte-minimal SVG path grammar      |
+---------------------------------+---------------------------------+
                                  |
                                  v
                     [Clean, Compact SVG Output]
```

## Workspace Crates

| Crate | Stage | Responsibility | Key Entry Points |
| --- | --- | --- | --- |
| [`kurva-types`](crates/kurva-types) | Contracts | Shared IR (`Point2D`, `IndexedRaster`, `RawContour`, `SimplifiedPolyline`, `VectorPath`, `FitQualityReport`, `TRANSPARENT_INDEX`). Zero internal dependencies. | Core types & JSON schema invariants |
| [`kurva-color`](crates/kurva-color) | Stage 1 | RGBA/RGB Oklab quantization, JPEG de-ringing, thin-stroke/counter guards, Auto-K discovery, AA unmixing, targeted sliver reassignment. | `load_and_quantize_rgba`, `quantize_rgba`, `reassign_halo_slivers` |
| [`kurva-contour`](crates/kurva-contour) | Stage 2 | Watertight multi-material border following, shell/hole winding, corridor-clamped RGB & alpha subpixel refinement. | `extract_contours_with_rgba`, `extract_contours_with_rgb` |
| [`kurva-poly`](crates/kurva-poly) | Stage 3 | $O(n)$ clearance field, curve-preserving DP simplification, cusp anchoring, shared-vertex junction locking. | `simplify_contours` |
| [`kurva-fit`](crates/kurva-fit) | Stage 4 | Mixed straight/circle/cubic decomposition, Gauss-Newton refinement, quality diagnostics, narrow-band raster knot alignment. | `fit_polylines_with_report`, `refine_paths_against_raster` |
| [`kurva-svg`](crates/kurva-svg) | Stage 5 | Topological hole suppression, signed-area underlay sorting, integer-lattice quantization, byte-minimal command grammar. | `render_svg_with_options`, `write_svg_with_options` |
| [`kurva-cli`](crates/kurva-cli) | CLI | Executable orchestrator, Auto Mode controller, bounded critic loop, and per-stage profiling output. | `kurva` binary |

## Installation

### Build from Source

Requires Rust `1.88` or newer (2021 Edition).

```bash
git clone https://github.com/annaqibz01/kurva.git
cd kurva
cargo build --workspace --release
```

The compiled executable is placed at `./target/release/kurva` (or `./target/release/kurva.exe` on Windows). To install directly onto your `PATH`:

```bash
cargo install --path crates/kurva-cli
```

Release notes and source archives are published on the [GitHub Releases](https://github.com/annaqibz01/kurva/releases) page.

## CLI Usage

Auto Mode (`--preset auto`) is active by default, inspecting image contrast, edge density, JPEG ringing, and transparency before selecting quantization and geometry tolerances. Any individual flag overrides Auto Mode for that specific parameter.

```text
USAGE:
    kurva -i <INPUT> -o <OUTPUT> [OPTIONS]

OPTIONS:
    -i, --input <PATH>             Input raster image (PNG or JPEG)
    -o, --output <PATH>            Output SVG file path
    -c, --colors <INT>             Maximum palette colors [default: auto, range: 1..=256]
        --error-threshold <FLOAT>  Bezier fitting tolerance [default: auto]
        --corner-threshold <FLOAT> Cusp angle in degrees [default: auto]
        --epsilon <FLOAT>          RDP polyline tolerance in pixels [default: auto]
        --precision <2|3>          Coordinate decimal scale [default: auto]
        --preset <NAME>            auto | logo | illustration | fast [default: auto]
    -v, --verbose                  Log per-stage timings and metrics
    -q, --quiet                    Suppress informational output
    -h, --help                     Print this message
    -V, --version                  Print version
```

### Common Examples

```bash
# 1. Recommended default (Auto Mode handles palette K, transparency, and geometry)
kurva -i logo.png -o logo.svg -v

# 2. Force an explicit palette cap and higher coordinate decimal precision
kurva -i badge.jpg -o badge.svg -c 8 --precision 3

# 3. Use a speed-oriented manual preset
kurva -i illustration.png -o illustration.svg --preset fast
```

## Programmatic Library Usage

Each library crate can also be composed directly from Rust:

```rust
use std::fs;
use kurva_color::{ArtworkProfile, QuantizeOptions};
use kurva_svg::RenderOptions;

let bytes = fs::read("input.png")?;
let qres = kurva_color::load_and_quantize_rgba(&bytes, QuantizeOptions::default())?;

let contours = kurva_contour::extract_contours_with_rgba(&qres.raster, &qres.rgba_bytes)?;
let polylines = kurva_poly::simplify_contours(
    &contours,
    qres.auto_tuning.epsilon,
    qres.auto_tuning.corner_threshold,
)?;

let (mut paths, _report) =
    kurva_fit::fit_polylines_with_report(&polylines, qres.auto_tuning.error_threshold)?;

if matches!(
    qres.diagnostics.profile,
    ArtworkProfile::CrispLogoText | ArtworkProfile::NoisyJpegLogo
) && paths.len() <= 256
{
    kurva_fit::refine_paths_against_raster(
        &mut paths,
        &qres.rgba_bytes,
        &qres.raster.palette,
        qres.raster.width,
        qres.raster.height,
        0.30,
    );
}

let svg = kurva_svg::render_svg_with_options(
    &paths,
    &qres.raster.palette,
    qres.raster.width,
    qres.raster.height,
    RenderOptions {
        scale: qres.auto_tuning.precision,
        allow_underlay: !qres.diagnostics.has_transparency,
    },
)?;
```

## Benchmarks & Visual Verification (`v1.0.0`)

Measured with `./target/release/kurva -v` on a 2-vCPU Linux VM (`--preset auto`), rendering every generated SVG back to raster pixels in headless Chrome (`page.goto`) to verify visual fidelity against the original source image (`visRMSE`: alpha-composited visual RMSE; baseline `d226c1b` = pre-v1.0.0 optimization pass):

| Test Asset | Dimensions | Latency (`Before -> v1.0.0`) | SVG Size (`Before -> v1.0.0`) | Curve Spans | Visual RMSE | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| `bench_2048` (4-color geometry) | `2048x2048` | `5555.9 -> 1210.2 ms` (`4.59x`) | `24870 -> 3321 B` (`-86.6%`) | `1306 -> 282` | `2.05` | `129.9 MiB` |
| `product_logo_256` (transparent circles) | `256x256` | `107.6 -> 81.8 ms` (`1.32x`) | `4417 -> 2510 B` (`-43.2%`) | `258 -> 85` | `6.67` | `21.4 MiB` |
| `brand_jpeg` (JPEG + micro text) | `420x150` | `136.0 -> 84.5 ms` (`1.61x`) | `13928 -> 10706 B` (`-23.1%`) | `711 -> 684` | `7.63` | `21.4 MiB` |
| `ubuntu_logo_text_dark` (white text/alpha) | `256x89` | `47.7 -> 34.4 ms` (`1.39x`) | `4462 -> 2937 B` (`-34.2%`) | `155 -> 124` | `8.48` | `21.4 MiB` |
| `gnupg_diagram` (technical diagram) | `1052x744` | `4767.1 -> 2453.1 ms` (`1.94x`) | `251997 -> 239950 B` (`-4.8%`) | `18190 -> 18093` | `15.89` | `28.4 MiB` |

### Scope & Honest Limitations

`kurva` targets logos, icons, typography, emblems, diagrams, and flat/cel-shaded artwork. By design in v1.0.0:
- Output uses flat solid `<path>` fills rather than synthetic `<linearGradient>` or gradient meshes, so smooth photographic or airbrushed gradients quantize into discrete tonal bands.
- Extremely small raster text (around `6-8 px` cap height on dense charts or diagrams) remains bounded by source pixel resolution.

## Development & Quality Gates

Every change in this workspace is verified against strict formatting, lint, safety, and deterministic fixture gates (144 unit, JSON fixture, CLI, and E2E tests):

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Boundary JSON fixtures live in [`fixtures/`](fixtures) (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`) and are validated automatically by `fixture_test.rs` integration suites across crates.

## License

kurva is dual-licensed under either of:

- **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**, for open-source use under the terms of [`LICENSE-AGPL-3.0`](LICENSE-AGPL-3.0)
- **Commercial License**, for proprietary, closed-source, or commercial deployments without AGPLv3 copyleft obligations, see [`LICENSE-COMMERCIAL`](LICENSE-COMMERCIAL)

For commercial licensing inquiries, contact `nagibmnagib01@gmail.com`. See [`NOTICE`](NOTICE) for attribution and third-party dependency notices.

Copyright (c) 2026 annaqibz01.
