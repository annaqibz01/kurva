# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.7.0] - 2026-12-07

### Added

- `kurva-poly` & `kurva-fit`: Added full analytic primitive alphabet (`primitives_fit.rs`: circles, Halir-Flusser ellipses, rounded rects, regular polygons, stars, circular/elliptical arcs) and `GlobFit 2D` global relation graph solver (`globfit_2d.rs`, `globfit_solve.rs`) with transitive closure pruning, cycle consistency verification, Kanizsa T-junction collinear continuations, and collinear segment collapse.
- `kurva-color`: Added 3-color barycentric simplex soft unmixing (`unmix_simplex.rs`) with sparsity regularization and edge-preserving guided weights for `T`/`Y`-junctions, plus Discontinuity-Aware Mumford-Shah gradient orientation, radial focus, and 1D stop placement (`mumford_shah.rs`).
- `kurva-svg`: Added Region Supporting Tree (`supporting_tree.rs`) back-to-front layer ordering over the RAG using containment, T-junction occlusion cues, and figure-ground area ratios, plus exact `<circle>`, `<ellipse>`, and `<rect rx="...">` emission (`primitive_emit.rs`).
- `kurva-eval`: Completed Phase 1 5D Pareto Gate hardening with lossless `PixelArt` routing, Analytical Green's Theorem LM + Adaptive SI-MVC, Extrema/Inflection anchoring + `kurbo` area-moment subdivision.

### Fixed

- `kurva-fit`: Guarded micro-typography extrema snapping (`chord < 2.75 px` or `bbox minor < 2.5 px`) with post-snap Green's theorem tangent arm re-optimization (`extrema_anchor.rs`, `bezigon_opt.rs`), and eliminated adjacent-segment hairpin foldbacks in `simvc_guard.rs` (`SelfX = 0` across all 8 benchmark categories).

## [2.6.2] - 2026-12-07

### Added

- `kurva-eval`: Added 5-Dimensional Pareto Gate evaluation harness (`visRMSE`, `Oklab dE95`, `Segments`, `SVG KB`, `SelfX`, `Lat(ms)`) across 8 artwork categories.
- `kurva-poly` & `kurva-color`: Integrated `KMLP` v1 64-byte aligned INT8 QAT inference engine with 17-vertex 48-feature Residual Corner MLP `v2` (`96.87%` INT8 validation / `98.33%` gated accuracy) and 64-feature Profile MLP (`99.96%` validation accuracy).

### Fixed

- Upstream P0/P1 robustness fixes across the vectorization pipeline.
- Resolved `clippy::needless-range-loop` diagnostics in `kurva-fit` (`graph_fit.rs`) and `kurva-color` (`gradient_fit.rs`, `oklab_soa.rs`).

## [2.6.1] - 2026-12-07

### Added

- `kurva-color`: Added morphological 1-2 px ridge protection, profile-gated monotonic AA ramp unmixing (preserving `SmallTypography` and `PixelArt` sub-pixel ramps), and shaded monochrome emblem routing (`delta_L > 0.35`, `p90_chroma < 0.08`).
- `kurva-poly`: Added high-contrast micro-corner chamfer locking, hard-corner sub-chain splitting (`<= 120` vertices) prior to PolyFit DP, and selective regional bilateral symmetry with `BTreeMap` spatial bucketing.
- `kurva-fit`: Added contrast-adaptive spline fairing, contrast-gated 10-DOF Green's theorem iteration budgeting, parallel-wall stroke fairing, and deterministic non-self-intersection control-polygon guards.

## [2.6.0] - 2026-12-07

### Added

- `kurva-poly`: Added offline-trained `int8`-quantized Tiny-MLP (`10 -> 24 -> 16 -> 3`, `715` parameters, `~739 B` static weights) for scale-invariant, reversal-equivariant 3-way PolyFit corner classification (`SingleCurve`, `LineLine`, `CurveLine`) with a `>= 0.70` confidence gate.
- `kurva-color`: Added offline-trained `int8`-quantized Tiny-MLP (`12 -> 24 -> 16 -> 4`, `780` parameters, `~804 B` static weights) for perceptual JPEG/edge artifact and artwork profile classification (`NoisyJpegLogo`, `CrispLogoText`, `SmallTypography`, `Other`) with zero-allocation stack inference.
- `kurva-eval`: Added deterministic offline synthetic dataset generators, Adam + cosine-decay trainer (`train_tiny_mlp`), and symmetric `int8` weight exporter without adding any ML runtime dependencies to release binaries.

## [2.5.0] - 2026-12-07

### Added

- `kurva-svg` & `kurva-types`: Added `SvgExportOptions`, `StackingMode` (`auto`, `stacked`, `cutout`), `GapFillerMode` (`auto`, `off`, `<px>` with perceptual Oklab midpoint strokes, `vector-effect="non-scaling-stroke"`, and `<clipPath>`), native SVG `A` arc emission for circular/elliptical primitives (`arc_emit.rs`, `arc_primitives.rs`), `GroupByMode` (`none`, `color`, `parent`, `layer`), and `DrawStyle` (`fill`, `stroke-edges`).
- `kurva-color`: Enabled `WebP`, `GIF`, `BMP`, and `TIFF` raster decoders (`default-features = false` on `image`) and added pure safe-Rust `OklabSoaBuffer` (`CHUNK = 8`) in `oklab_soa.rs` for SIMD auto-vectorization.
- `kurva-export` & `kurva-cli`: Added `#![forbid(unsafe_code)]` CAD/print exporter crate supporting ASCII DXF (`R12` and `R2000`), Vector PDF 1.4, and DSC EPS 3.0, and exposed `--stacking`, `--gap-filler`, `--group-by`, `--draw-style`, and `--format svg|dxf|pdf|eps` CLI flags.

## [2.2.0] - 2026-12-06

### Added

- `kurva-color`: 7-profile multi-scenario router (`CrispLogoText`, `NoisyJpegLogo`, `PixelArt`, `LineArtSketch`, `GradientArtwork`, `DetailedIllustration`, `PhotoVector`) with integer upscale detection (`profile.rs`), Bradley-Roth $O(N)$ integral-image adaptive thresholding (`adaptive_bw.rs`), edge-aware & hierarchical Oklab watershed (`watershed.rs`), and linear/radial Oklab gradient regression with RAG depth ordering (`gradient_fit.rs`, `gradient_fit_geom.rs`).
- `kurva-contour`: Kopf-Lischinski Voronoi pixel-art depixelizer (`depixelize.rs`, `depixelize_voronoi.rs`, `depixelize_graph.rs`) and frame-field-guided skeletonization + X-junction centerline tracer (`centerline.rs`, `centerline_trace.rs`).
- `kurva-svg`: Single-stroke open-chain SVG rendering (`graph_render.rs`), pure Safe Rust `<linearGradient>` / `<radialGradient>` serializer (`gradient_emit.rs`), and perceptual Oklab-to-sRGB midpoint stop synthesis (`gradient_oklab.rs`).
- `kurva-cli`, `kurva-eval`: End-to-end 7-profile pipeline routing and analytical stroke + gradient rasterization (`stroke_raster.rs`, `gradient_raster.rs`).

## [2.0.0] - 2026-12-06

### Added

- `kurva-poly`: Perception-aligned 4-term PolyFit dynamic programming simplification (`polyfit_dp.rs`), 3-way local corner classifier (`SingleCurve`, `LineLine`, `CurveLine`), and bounded global geometric regularity and symmetry solver (`regularity.rs`, `<= 0.35` px cap).
- `kurva-fit`: Deterministic narrow-band Green's Theorem pixel-coverage evaluator (`green_cov.rs`), 1-DOF analytical radial calibration for circular and elliptical primitives (`bezigon_radial.rs`), and 10-DOF overlapped piecewise bezigon and T/Y-junction optimizer (`bezigon_opt.rs`, `bezigon_junction.rs`) with real measured `vis_rmse` and `max_residual` reporting.
- `kurva-contour`, `kurva-svg`, `kurva-cli`, `kurva-eval`: Corner-preserving subpixel `VectorGraph` boundary export (`extract_vector_graph_with_rgba`), opaque region underlay parity in `render_svg_graph`, active `VectorGraph` default pipeline in `kurva-cli`, and 8-category Pareto benchmark parity in `kurva-eval`.

## [1.4.0] - 2026-12-06

### Added

- Persistent pointer-free planar `VectorGraph` intermediate representation (`kurva-types`) with `#[serde(default)]` extensibility, watertightness validation, and canonical signed-area `VectorPath` projection.
- Direct watertight half-edge `VectorGraph` export (`kurva-contour`) unpinning interior valence >= 3 junctions and deduplicating shared region boundaries.
- Single-pass shared-chain simplification (`kurva-poly`) and shared-chain curve fitting (`kurva-fit`) eliminating twin gaps across adjacent regions.
- Direct fixed-point `VectorGraph` SVG serialization (`kurva-svg`) with `#![forbid(unsafe_code)]`.
- End-to-end `VectorGraph` pipeline orchestration and pure-Rust `visRMSE` visual critic loop (`kurva-cli`) bounded to at most 1 retry.
- Non-iterative Halir-Flusser algebraic ellipse and rounded-rectangle primitive fitting (`kurva-fit`).

### Changed

- Luminance-guided $O(N)$ Oklab chroma denoising and interior-pixel trimmed-mean palette re-estimation (`kurva-color`).
- Decoupled asymmetric $G^1$ tangent magnitudes (`tau_in` / `tau_out`) in variational cubic Bezier fitting (`kurva-fit`).

## [1.1.0] - 2026-12-05

### Added

- Collinear halo pruning (`kurva-color`), JPEG ringing suppression, and scale-aware small-component speckle absorption (`4-12 px`) with protected thin strokes, valleys, and high-contrast text counters (`6`, `a`, `e`, `o`).
- Post-DP sharp corner promotion (`kurva-poly`) to preserve sharp cusps on diagonal rasterized triangles and hatching tips.
- Thin 1-px corridor guards (`kurva-contour`) preventing inward corner displacement on 1-px lines and thin glyph stems.
- Full-partition opaque underlay support (`kurva-svg`) emitting the largest-area layer as the base `<rect>` when multiple layers cover `>= 95%` of an opaque canvas, eliminating subpixel seams.
- Project attribution and third-party dependency `NOTICE` file included in the repository and release packages.
- Native OS setup installers in the release workflow: NSIS setup wizard (`-setup.exe`) for Windows, `.deb` package for Linux, and `.pkg` installer for macOS.
- Open-source community standards: `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `ACCESSIBILITY.md`, GitHub issue templates, and pull request template.
- Dependabot configuration (`.github/dependabot.yml`) for weekly `cargo` and `github-actions` updates.
- Engineering governance rules for branch-per-task `--no-ff` workflow and Semantic Versioning release tagging.

### Changed

- Compacted `GradientMap::normals` to `[i8; 2]` and freed intermediate quantization buffers early in `kurva-color`, bringing `2048x2048` peak RSS down to `~106-110 MiB` (within the `120 MB` target).
- Guarded `ArtworkProfile::PixelSharp` with `palette_len <= 8` so multi-band gradients are classified appropriately.
- Fixed filled-hole containment edge cases in `kurva-svg` and omitted redundant dominant background `<path>` emission when a full-canvas `<rect>` underlay is emitted.
- Refactored large modules across `kurva-color`, `kurva-fit`, and `kurva-svg` under SIG unit-size limits (`<= 350` lines/file).
- Transitioned project licensing from `MIT OR Apache-2.0` to dual licensing under `AGPL-3.0-only` (`LICENSE-AGPL-3.0`) and a Commercial License (`LICENSE-COMMERCIAL`).

## [1.0.0] - 2026-12-05

### Added

- Standalone `kurva` CLI with default Auto Mode (`CrispLogoText`, `NoisyJpegLogo`, `DetailedIllustration`, `PixelSharp`) and bounded 1-retry critic loop.
- Modular 7-crate pure safe Rust workspace (`kurva-types`, `kurva-color`, `kurva-contour`, `kurva-poly`, `kurva-fit`, `kurva-svg`, `kurva-cli`) with `#![forbid(unsafe_code)]`.
- Oklab perceptual quantization, `Auto-K` palette discovery, conditional JPEG de-ringing, dual linear/sRGB anti-aliasing unmixing, and RGBA transparency support.
- Watertight multi-material contour extraction, $O(n)$ spatial-hash polyline simplification, algebraic circle/arc + cubic Bezier fitting, and fixed-point SVG grammar optimization.
- Multi-OS CI matrix with MSRV `1.88` verification and automated GitHub Releases with SHA-256 checksums.

[Unreleased]: https://github.com/annaqibz01/kurva/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/annaqibz01/kurva/releases/tag/v2.0.0
[1.4.0]: https://github.com/annaqibz01/kurva/releases/tag/v1.4.0
[1.1.0]: https://github.com/annaqibz01/kurva/releases/tag/v1.1.0
[1.0.0]: https://github.com/annaqibz01/kurva/releases/tag/v1.0.0
