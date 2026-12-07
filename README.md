<div align="center">

<img src="assets/kurva-banner.svg" alt="kurva - Pure Safe Rust Raster-to-Vector Engine" width="100%" />

<p>
  <a href="https://github.com/annaqibz01/kurva/releases/latest">
    <img src="https://img.shields.io/github/v/release/annaqibz01/kurva?style=flat-square&color=2563eb&label=Release" alt="Latest Release" />
  </a>
  <a href="https://github.com/annaqibz01/kurva/actions/workflows/ci.yml">
    <img src="https://github.com/annaqibz01/kurva/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <a href="https://www.rust-lang.org/">
    <img src="https://img.shields.io/badge/Rust-1.88%2B-ea580c?style=flat-square" alt="Rust MSRV 1.88+" />
  </a>
  <a href="#safety--quality-guarantees">
    <img src="https://img.shields.io/badge/unsafe-0%25%20forbidden-16a34a?style=flat-square" alt="Zero Unsafe Rust" />
  </a>
  <a href="#license">
    <img src="https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-475569?style=flat-square" alt="Dual License" />
  </a>
</p>

<p>
  <strong>High-performance, modular raster-to-vector engine written in 100% safe Rust.</strong><br/>
  Sharp cusp preservation, perceptual Oklab anti-aliasing unmixing, full RGBA transparency, algebraic circle/arc fitting, and gapless topological SVG generation.
</p>

<p>
  <a href="#capabilities">Capabilities</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#cli-usage">CLI Usage</a> &middot;
  <a href="#architecture--pipeline">Architecture</a> &middot;
  <a href="#programmatic-library-usage">Library API</a> &middot;
  <a href="#reference-benchmarks">Benchmarks</a> &middot;
  <a href="#license">License</a>
</p>

</div>

---

`kurva` converts PNG, JPEG, WebP, GIF, BMP, and TIFF artwork (RGB and RGBA) into compact, production-grade SVG, DXF, PDF, and EPS documents. Rather than tracing jagged pixel staircases or emitting hazy anti-aliasing halos, it models boundaries across the full pipeline from Oklab color unmixing through constrained Bezier + circle fitting and fixed-point SVG grammar optimization.

## Capabilities

| Capability | Technical Highlights |
| --- | --- |
| **Default Auto Mode** | 7-profile multi-scenario artwork router (`CrispLogoText`, `NoisyJpegLogo`, `PixelArt`, `LineArtSketch`, `GradientArtwork`, `DetailedIllustration`, `PhotoVector`), integer pixel-art upscale detection, perceptual `Auto-K` palette discovery, and self-tuned geometry tolerances. |
| **Multi-Format Input & CAD/Print Export** | Decodes `PNG`, `JPEG`, `WebP`, `GIF`, `BMP`, and `TIFF` via pure-Rust codecs (`default-features = false`), and exports `SVG`, ASCII `DXF` (`R12`/`R2000`), Vector `PDF 1.4`, and DSC `EPS 3.0` via `kurva-export`. |
| **Pixel Art & Line Art** | Kopf-Lischinski (SIGGRAPH 2011) Voronoi pixel-art depixelizer (`Curves`, `Sparse Pixels`, `Islands`), Bradley-Roth $O(N)$ adaptive thresholding for uneven scans, and frame-field-guided skeleton centerline tracing. |
| **RGBA Transparency & De-Matting** | Full alpha channel preservation (`TRANSPARENT_INDEX`), alpha-coverage subpixel boundaries, dark-matte un-premultiplication, and automatic background underlay suppression on transparent artwork. |
| **Anti-Aliasing Unmixing & Typography** | Precomputed Oklab LUTs, safe-Rust SoA `OklabSoaBuffer` (`CHUNK = 8`), conditional 8x8 JPEG ringing smoothing, dual linear-RGB/sRGB unmixing, collinear halo pruning, and guards for 1-px glyph stems, micro-dots, and inner counters. |
| **Algebraic Arc & Bezier Fitting** | $O(n)$ spatial-hash clearance fields, perception-aligned 4-term PolyFit DP + global regularity solver, radial primitive calibration, and analytical Green's Theorem 10-DOF bezigon + junction optimization. |
| **Hybrid Perceptual Intelligence** | Offline-trained, static `int8`-quantized Tiny-MLP classifiers (`kurva-poly` `10->24->16->3` reversal-equivariant 3-way PolyFit corner classifier at `~739 B` and `kurva-color` `12->24->16->4` JPEG/edge profile classifier at `~804 B`) with zero-allocation stack inference and zero external ML/FFI crates. |
| **Production SVG & Gradient Output** | Persistent planar `VectorGraph` region rendering, `stacked`/`cutout` layering, perceptual Oklab anti-conflation `--gap-filler` with `<clipPath>`, native SVG `A` arc emission, `--group-by` containers, `--draw-style stroke-edges` for laser/CNC, `<linearGradient>`/`<radialGradient>` stops, and byte-minimal SVG path grammar. |
| **Pure Safe Rust** | `#![forbid(unsafe_code)]`, zero C/C++ bindings, typed `thiserror` diagnostics, and deterministic cross-platform output across Linux, Windows, and macOS. |

---

## Installation

### Prebuilt Binaries & Native Installers

Download portable archives (`.tar.gz`, `.zip`) and native OS installers (`.deb`, `-setup.exe`, `.pkg`) with `SHA256SUMS.txt` from the [Latest GitHub Release](https://github.com/annaqibz01/kurva/releases/latest).

### Build from Source

Requires Rust `1.88` or newer (2021 Edition):

```bash
git clone https://github.com/annaqibz01/kurva.git
cd kurva
cargo build --workspace --release --locked
```

The compiled executable is placed at `./target/release/kurva` (or `./target/release/kurva.exe` on Windows). To install directly onto your `PATH`:

```bash
cargo install --path crates/kurva-cli --locked
```

---

## CLI Usage

Auto Mode (`--preset auto`) is active by default, inspecting image contrast, edge density, JPEG ringing, and transparency before selecting quantization and geometry tolerances. Any individual flag overrides Auto Mode for that parameter.

```bash
# 1. Recommended default (Auto Mode handles palette K, transparency, and geometry)
kurva -i logo.png -o logo.svg -v

# 2. Force an explicit palette cap and higher coordinate decimal precision
kurva -i badge.webp -o badge.svg -c 8 --precision 3

# 3. Cutout SVG for vinyl/screen-print with anti-conflation gap-filler disabled
kurva -i illustration.png -o cutout.svg --stacking cutout --gap-filler off

# 4. Single-pass edge strokes for laser/CNC or CAD/print export (DXF, PDF, EPS)
kurva -i emblem.png -o emblem_edges.svg --draw-style stroke-edges
kurva -i emblem.png -o emblem.dxf --format dxf
kurva -i emblem.png -o emblem.pdf
```

<details>
<summary><strong>Full CLI Options Reference</strong></summary>

```text
USAGE:
    kurva -i <INPUT> -o <OUTPUT> [OPTIONS]

OPTIONS:
    -i, --input <PATH>             Input raster image (PNG, JPEG, WebP, GIF, BMP, TIFF)
    -o, --output <PATH>            Output file path (SVG, DXF, PDF, or EPS)
    -c, --colors <INT>             Maximum palette colors [default: auto, range: 1..=256]
        --error-threshold <FLOAT>  Bezier fitting tolerance [default: auto]
        --corner-threshold <FLOAT> Cusp angle in degrees [default: auto]
        --epsilon <FLOAT>          RDP polyline tolerance in pixels [default: auto]
        --precision <2|3>          Coordinate decimal scale [default: auto]
        --preset <NAME>            auto | logo | illustration | fast [default: auto]
        --stacking <MODE>          auto | stacked | cutout [default: auto]
        --gap-filler <MODE>        auto | off | <px> [default: auto]
        --group-by <MODE>          none | color | parent | layer [default: none]
        --draw-style <STYLE>       fill | stroke-edges [default: fill]
        --format <FMT>             svg | dxf | pdf | eps [default: auto from -o]
    -v, --verbose                  Log per-stage timings and metrics
    -q, --quiet                    Suppress informational output
    -h, --help                     Print this message
    -V, --version                  Print version
```

</details>

---

## Architecture & Pipeline

The workspace forms a strictly acyclic library DAG rooted at `kurva-types`. Each processing stage runs standalone against typed intermediate representations and JSON boundary fixtures (`fixtures/`), while `kurva-cli` orchestrates Auto Mode telemetry, narrow-band raster refinement, and bounded critic retries.

```mermaid
flowchart LR
    In["Input Image (PNG / JPEG / WebP / GIF / BMP / TIFF)"] --> Color["1. kurva-color\nOklab LUT & SoA, Denoise,\nAuto-K, AA Unmixing"]
    Color -->|"IndexedRaster + AutoTuning"| Contour["2. kurva-contour\nKARST-v2 VectorGraph,\nSubpixel Localization"]
    Contour -->|"VectorGraph"| Poly["3. kurva-poly\nPolyFit 4-Term DP +\nGlobal Regularity Solver"]
    Poly -->|"Simplified VectorGraph"| Fit["4. kurva-fit\nGreen-Theorem 10-DOF Bezigon\n+ Radial Calibration"]
    Fit -->|"Fitted VectorGraph"| Svg["5. kurva-svg / kurva-export\nALTO-v3 SVG & DXF/PDF/EPS"]
    Svg --> Out["SVG / DXF / PDF / EPS Output"]
    Fit -.->|"Bounded 1-Retry Critic Loop (kurva-cli)"| Color
```

### Workspace Crates

| Crate | Stage | Responsibility | Key Entry Points |
| --- | --- | --- | --- |
| [`kurva-types`](crates/kurva-types) | Contracts | Shared IR (`Point2D`, `IndexedRaster`, `VectorGraph`, `VectorPath`, `SvgExportOptions`, `FitQualityReport`, `TRANSPARENT_INDEX`). Zero internal dependencies. | Core types & JSON schema invariants |
| [`kurva-color`](crates/kurva-color) | Stage 1 | RGBA/RGB Oklab quantization (`OklabSoaBuffer`), WebP/GIF/BMP/TIFF decoding, JPEG de-ringing, thin-stroke/counter guards, Auto-K discovery, AA unmixing. | `load_and_quantize_rgba`, `quantize_rgba`, `reassign_halo_slivers` |
| [`kurva-contour`](crates/kurva-contour) | Stage 2 | Watertight multi-material half-edge `VectorGraph` export, shell/hole winding, corner-preserving RGB & alpha subpixel refinement. | `extract_vector_graph_with_rgba`, `extract_contours_with_rgba` |
| [`kurva-poly`](crates/kurva-poly) | Stage 3 | $O(n)$ clearance field, perception-aligned 4-term PolyFit DP, 3-way corner classification, and bounded global regularity solver. | `simplify_graph`, `simplify_contours` |
| [`kurva-fit`](crates/kurva-fit) | Stage 4 | Straight/circle/ellipse/rounded-rect + cubic Bezier fitting, 1-DOF radial calibration, and Green's Theorem 10-DOF bezigon & junction optimizer. | `fit_and_optimize_graph`, `fit_graph`, `fit_polylines_with_report` |
| [`kurva-svg`](crates/kurva-svg) | Stage 5 | Planar `VectorGraph` rendering, `stacked`/`cutout` modes, `--gap-filler`, native `A` arcs, `--group-by`, `--draw-style stroke-edges`, fixed-point grammar. | `render_svg_graph_with_options`, `render_svg_graph_with_precision` |
| [`kurva-export`](crates/kurva-export) | Export | Pure safe-Rust (`#![forbid(unsafe_code)]`) CAD & print serializers for ASCII DXF (`R12`/`R2000`), Vector PDF 1.4, and DSC EPS 3.0. | `render_dxf`, `render_pdf`, `render_eps` |
| [`kurva-cli`](crates/kurva-cli) | CLI | Executable orchestrator, Auto Mode controller, bounded critic loop, format dispatch, and per-stage profiling output. | `kurva` binary |

---

## Programmatic Library Usage

<details>
<summary><strong>Compose the Rust library crates directly in your application</strong></summary>

```rust
use std::fs;
use kurva_color::QuantizeOptions;

let bytes = fs::read("input.png")?;
let qres = kurva_color::load_and_quantize_rgba(&bytes, QuantizeOptions::default())?;

let graph = kurva_contour::extract_vector_graph_with_rgba(&qres.raster, &qres.rgba_bytes)?;
let simplified = kurva_poly::simplify_graph(
    &graph,
    qres.auto_tuning.epsilon,
    qres.auto_tuning.corner_threshold,
)?;

let (fitted, _report) = kurva_fit::fit_and_optimize_graph(
    &simplified,
    &qres.raster,
    Some(&qres.rgba_bytes),
    qres.auto_tuning.error_threshold,
)?;

let svg = kurva_svg::render_svg_graph_with_precision(&fitted, qres.auto_tuning.precision)?;
```

</details>

---

## Reference Benchmarks

Measured with `./target/release/kurva -v --preset auto` on a 2-vCPU Linux VM, rendering generated SVGs back to raster pixels in headless Chrome to verify visual fidelity (`visRMSE`: alpha-composited visual RMSE against source pixels):

| Test Asset | Dimensions | Latency | SVG Size | Visual RMSE | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| `bench_2048` (4-color geometry) | `2048x2048` | `~1.3 s` | `15.1 KB` | `2.36` | `105.8 MiB` |
| `crisp_logo_256` (transparent star/circle) | `256x256` | `~42 ms` | `2.0 KB` | `6.92` | `15.4 MiB` |
| `typography_400` (1-px rule & small text) | `400x140` | `~43 ms` | `6.9 KB` | `7.58` | `15.7 MiB` |
| `noisy_jpeg_320` (65% JPEG + small text) | `320x200` | `~95 ms` | `5.0 KB` | `8.14` | `15.7 MiB` |
| `triple_emblem_512` (triple junctions) | `512x512` | `~150 ms` | `3.2 KB` | `4.39` | `20.2 MiB` |

### Scope & Honest Limitations

`kurva` targets logos, icons, typography, emblems, diagrams, and flat/cel-shaded artwork. By design:
- Output uses flat solid `<path>` fills rather than synthetic `<linearGradient>` or gradient meshes, so smooth photographic or airbrushed gradients quantize into discrete tonal bands.
- Extremely small raster text (around `6-8 px` cap height on dense charts or diagrams) remains bounded by source pixel resolution.

---

## Safety & Quality Guarantees

Every change in this workspace is verified against strict formatting, lint, safety, and deterministic fixture gates (144 unit, JSON fixture, CLI, and E2E tests):

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Boundary JSON fixtures live in [`fixtures/`](fixtures) (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`) and are validated automatically by `fixture_test.rs` integration suites across crates.

---

## Documentation & Community

- [Release History (`CHANGELOG.md`)](CHANGELOG.md)
- [Contributing Guidelines (`CONTRIBUTING.md`)](CONTRIBUTING.md)
- [Contributor License Agreement (`CLA.md`)](CLA.md)
- [Security Policy (`SECURITY.md`)](SECURITY.md)
- [Accessibility (`ACCESSIBILITY.md`)](ACCESSIBILITY.md)
- [Code of Conduct (`CODE_OF_CONDUCT.md`)](CODE_OF_CONDUCT.md)
- [Third-Party Notices (`NOTICE`)](NOTICE)

## License

`kurva` is dual-licensed under either of:

- **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**, for open-source use under the terms of [`LICENSE-AGPL-3.0`](LICENSE-AGPL-3.0)
- **Commercial License**, for proprietary, closed-source, or commercial deployments without AGPLv3 copyleft obligations, see [`LICENSE-COMMERCIAL`](LICENSE-COMMERCIAL)

For commercial licensing inquiries, contact `nagibmnagib01@gmail.com`. See [`NOTICE`](NOTICE) for attribution and third-party dependency notices.

Copyright (c) 2026 annaqibz01.
