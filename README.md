# kurva

High-performance, modular raster-to-vector engine written in Rust, engineered for sharp cusp preservation, clean anti-aliasing unmixing, full alpha transparency, and gapless topological segmentation.

`kurva` converts raster artwork (PNG/JPG, RGB/RGBA) into compact, production-ready SVG paths. It targets the failure modes that make traditional vectorizers unusable for professional work: blunted corners on emblems and mascots, anti-aliasing gray halos and dark matte fringes, fragmented circles and wobbly typography stems, and hairline seams between adjacent color regions.

## Project Status

Active development (v0.1.0+). All seven workspace crates are fully implemented end-to-end with Vector Magic-style **Auto Mode** as the default CLI behavior, RGBA transparency support, KARST-v2 watertight contours, AEGIS-v2 curvature simplification, ORPHEUS-v2 variational Bezier + circle/straight decomposition, and ALTO-v3 byte-optimal SVG serialization.

## Core Pillars

### Perceptual Oklab Quantization, Alpha & AA Unmixing

`kurva-color` converts pixels to Oklab using precomputed sRGB lookup tables, filters conditional 8x8 JPEG ringing, isolates pure flat interiors from 1-3 px anti-aliasing ramps and semi-transparent edges, discovers natural palette sizes automatically (`Auto-K`), and resolves transition pixels via multi-pass dual linear-RGB/sRGB unmixing while safeguarding 1-px typography stems, inner letter counters, and punctuation micro-dots.

### Cusp & Circle-Preserving Vectorization

`kurva-poly` preserves sharp `G0` cusps and high-valence triple junctions while keeping smooth curve samples intact and collapsing straight staircases in $O(n)$ via spatial-hash clearance fields. `kurva-fit` separates exact straight runs from curved arcs, fits algebraic circles/arcs cleanly, and optimizes cubic Bezier knots and tangents via PDAS + Gauss-Newton.

### Acyclic Crate Graph with Closed-Loop Control

Every library stage depends only on `kurva-types` with zero cyclic crate dependencies, allowing isolated verification against deterministic JSON fixtures in `fixtures/`. At runtime, `kurva-cli` acts as a lightweight closed-loop orchestrator driving Auto Mode telemetry, narrow-band raster coverage refinement, and bounded critic feedback.

### Pure Rust and Zero Unsafe

The entire engine is native Rust with no `unsafe` blocks, no C/C++ bindings, and no external vision runtimes. Library crates use typed `thiserror` enums, running deterministically across Linux, Windows, and macOS.

## Architecture Pipeline

```text
[Raw Bitmap (PNG/JPG RGB/RGBA)]
          |
          v
+-------------------------+
|       kurva-color       |  Oklab LUT, JPEG denoise, stroke guard, Auto-K, linear AA unmix
+------------+------------+
             | IndexedRaster + ImageDiagnostics + AutoTuning
             v
+-------------------------+
|      kurva-contour      |  KARST-v2 watertight cell complex + RGB/alpha subpixel localization
+------------+------------+
             | RawContourList
             v
+-------------------------+
|        kurva-poly       |  AEGIS-v2 O(n) clearance, curve-preserving DP, cusp/junction locks
+------------+------------+
             | SimplifiedPolyline
             v
+-------------------------+
|        kurva-fit        |  ORPHEUS-v2 straight + circle + PDAS cubic Bezier + raster refine
+------------+------------+
             | VectorPathList + FitQualityReport  (bounded feedback loop via kurva-cli)
             v
+-------------------------+
|        kurva-svg        |  ALTO-v3 fixed-point lattice, byte-optimal grammar, gapless layers
+------------+------------+
             |
             v
[Optimized SVG Output]
```

## Workspace Crate Layout

| Crate | Stage | Responsibility | Contract |
| --- | --- | --- | --- |
| `kurva-types` | Contracts | Shared geometry, IR definitions, and additive telemetry reports. Zero internal dependencies. | Types only |
| `kurva-color` | 1 | RGBA/RGB perceptual Oklab quantization, AA unmixing, typography protection, and Auto-Tuning. | `&[u8]` + dims -> `QuantizedResult` |
| `kurva-contour` | 2 | KARST-v2 watertight border following, shell/hole winding, and RGB/alpha subpixel localization. | `IndexedRaster` (+ RGBA) -> `RawContourList` |
| `kurva-poly` | 3 | $O(n)$ spatial-hash clearance, curve-preserving DP simplification, cusp and triple-junction locks. | `RawContourList` -> `Vec<SimplifiedPolyline>` |
| `kurva-fit` | 4 | Straight/circle/cubic decomposition, variational PDAS + Gauss-Newton fitting, narrow-band raster refinement. | `&[SimplifiedPolyline]` -> `VectorPathList` |
| `kurva-svg` | 5 | Fixed-point lattice quantization, byte-minimal SVG path grammar, signed-area ordering, and transparency handling. | `VectorPathList` + palette -> SVG document |
| `kurva-cli` | Orchestrator | Auto Mode controller, bounded critic feedback, stage telemetry, and CLI executable. | Input raster -> output SVG |

## Building and Development

Requirements: Rust 1.88 or newer, 2021 Edition.

```bash
# Release build of every workspace member
cargo build --workspace --release

# Full test suite (unit, fixture, CLI, and E2E tests)
cargo test --workspace

# Lint and formatting gates; zero warnings tolerated
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

Running the orchestrator (Auto Mode is enabled by default):

```bash
cargo run --release -p kurva-cli -- -v -i input.png -o output.svg
```

## License

Dual-licensed under either of:

- MIT License, see [`LICENSE-MIT`](LICENSE-MIT)
- Apache License, Version 2.0, see [`LICENSE-APACHE`](LICENSE-APACHE)

Copyright (c) 2026 annaqibz01.
