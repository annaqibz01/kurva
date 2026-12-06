# 10. Maintainability, Modularity, and Numerical Determinism

Aligned with the **SIG (Software Improvement Group) Maintainability Model**, **ISO/IEC 25010:2023** (Maintainability, Reliability, Performance Efficiency), and **ISO/IEC 5055** (Automated Source Code Quality Measures).

## 1. SIG Maintainability Metrics

1. **Volume & Unit Size**:
   - Production `.rs` source files MUST target `<= 300` lines (soft target) and MUST NOT exceed `350` lines (hard limit).
   - Test modules (`#[cfg(test)]`, `tests.rs`, `tests/*.rs`) are exempt from the 350-line file cap so regression coverage remains thorough without artificial fragmentation.
   - Keep individual functions focused and cohesive (`<= 60` lines recommended, single clear responsibility).
2. **Unit Complexity (Cyclomatic Complexity)**:
   - Keep control flow flat using early returns (`?`, `continue`, guard clauses) and extracted pure helper functions.
   - Limit nesting depth to `<= 4` levels in production code.
3. **Duplication Control**:
   - Do not duplicate non-trivial algorithms or geometric formulas across modules or crates. Factor shared primitives into crate-local helpers or `kurva-types`.
4. **Unit Interfacing**:
   - Keep function parameter counts concise (`<= 5` parameters recommended). Bundle related thresholds, tolerances, and flags into typed option/config structs with explicit defaults.
5. **Module Coupling & Component Independence**:
   - Compile-time dependencies between library crates MUST remain a strictly acyclic Directed Acyclic Graph (DAG) rooted at `kurva-types`:
     `kurva-types` -> `kurva-color` -> `kurva-contour` -> `kurva-poly` -> `kurva-fit` -> `kurva-svg` -> `kurva-cli`.
   - Never introduce cyclic crate dependencies or global mutable state (`static mut`, global `OnceLock` caches holding mutable pipeline state).
   - Downstream telemetry and refinement MUST use additive, backward-compatible Intermediate Representation (IR) extensions (`#[serde(default)]`) and bounded closed-loop orchestration (`<= 1` critic retry) exclusively inside `kurva-cli`.

## 2. Numerical Precision & Determinism (ISO/IEC 25010 Reliability & Functional Suitability)

- **Precision Split**:
  - Use `f64` for continuous geometry, subpixel contour localization, simplification, algebraic circle/arc fitting, Bezier fitting, and error evaluation.
  - Use `f32` and precomputed lookup tables (LUTs) for dense per-pixel raster stages in `kurva-color` to preserve cache locality and memory budgets.
- **Floating-Point Comparisons**:
  - Never compare floating-point values directly with `==` or `!=`. Always use explicit machine epsilon (`f64::EPSILON`) or domain-calibrated geometric tolerances.
- **Cross-Platform Determinism**:
  - All algorithms MUST produce identical outputs across Linux, Windows, and macOS given identical inputs.
  - Prohibit non-deterministic RNG seeds. Whenever iterating over hash-backed collections (`HashMap`, `HashSet`) to emit ordered geometry or SVG output, sort canonically by deterministic keys or use `BTreeMap`/`BTreeSet`/indexed vectors.

## 3. Workspace Pipeline Contracts & Performance Efficiency (ISO/IEC 25010)

- **Toolchain Baseline**: Rust 2021 Edition (`rust-version = "1.88"`), Cargo workspace monorepo, cross-platform support (Linux, Windows, macOS).
- **Crate Responsibilities**:
  1. `kurva-types`: Fundamental geometry/IR types (`Point2D<T>`, `ColorRgb`, `IndexedRaster`, `RawContour`, `SimplifiedPolyline`, `BezierSegment`, `VectorPath`, `FitQualityReport`, and persistent planar `VectorGraph` IR). Reserves `u8::MAX` (`255`) in `IndexedRaster::indices` for transparent pixels. Zero internal dependencies.
  2. `kurva-color`: Conditional JPEG denoising, typography/thin-stroke protection, Oklab segmentation, adaptive/Auto-K quantization, dual linear/sRGB AA unmixing, `ImageDiagnostics` & `AutoTuning`.
  3. `kurva-contour`: Watertight KARST-v2 half-edge cell complex extraction, linear-light RGB / alpha-coverage subpixel localization, and direct watertight `VectorGraph` export (`extract_vector_graph`).
  4. `kurva-poly`: Non-telescoping DP and $O(n)$ spatial-hash clearance simplification preserving curved samples, `Cusp` corners, triple-junction locks, and single-pass `VectorGraph` chain simplification (`simplify_graph`).
  5. `kurva-fit`: Straight + algebraic circle/arc + PDAS/Gauss-Newton cubic Bezier fitting with shared-edge memoization, single-pass `VectorGraph` chain fitting (`fit_graph`), and $O(\text{perimeter})$ narrow-band raster refinement.
  6. `kurva-svg`: Fixed-point coordinate lattice serialization, byte-optimal SVG commands (`M/L/H/V/C/S/Q/T/Z`), signed-area layer sorting, transparency without background underlay rects, and direct `VectorGraph` SVG rendering (`render_svg_graph`).
  7. `kurva-cli`: End-to-end `VectorGraph` pipeline orchestrator, Auto Mode defaults, CLI overrides, and bounded (`<= 1` retry) real `visRMSE` visual critic feedback loop.
- **Efficiency & Dependencies**:
  - Prefer $O(n)$ or spatial-hash / narrow-band algorithms over naive $O(n^2)$ geometric scans.
  - Respect workspace non-functional targets: fast-path logo conversion (`<= 150 ms`), complex closed-loop refinement (`<= 400 ms`), and bounded peak RSS (`<= 120 MB` at `2048x2048`).
  - Zero heavy native dependencies: no C/C++ FFI bindings (e.g., OpenCV) and no Python runtime dependencies. Lightweight CPU data parallelism MUST use pure safe Rust (`std::thread::scope`).
