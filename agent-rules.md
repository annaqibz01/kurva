# AI Coding Agent Directives: kurva

This document serves as the unified engineering contract index for the `kurva` repository. All AI agents and contributors MUST comply with these directives and the modular rule specifications under `.agent/rules/`.

---

## 1. Modular Rule Index & Standards Alignment

| Rule Document | Scope | Governing Standards |
| --- | --- | --- |
| [00-governance-and-language.md](.agent/rules/00-governance-and-language.md) | Mandatory professional English, zero-emoji policy, commenting integrity, single source of truth | ISO/IEC 12207, ISO/IEC 25010 |
| [10-iso-25010-and-sig-maintainability.md](.agent/rules/10-iso-25010-and-sig-maintainability.md) | Unit size/complexity/duplication/interfacing, acyclic crate DAG, numerical determinism, performance budgets | SIG Maintainability Model, ISO/IEC 25010:2023, ISO/IEC 5055 |
| [20-international-security-standards.md](.agent/rules/20-international-security-standards.md) | Zero `unsafe`, panic-free libraries, untrusted raster overflow bounds, SVG injection prevention, supply-chain hygiene | ISO/IEC 27001, ISO/IEC 27034, ISO/IEC 5055, OWASP ASVS, NIST SSDF (SP 800-218), CWE Top 25, SLSA |
| [30-rust-quality-and-verification.md](.agent/rules/30-rust-quality-and-verification.md) | One-shot verification gates (`fmt`, `check`, `clippy`, `test`, `build --release`), tiered tests, context sync | ISO/IEC 25010 Testability, ISO/IEC 12207 |
| [40-git-and-commit-workflow.md](.agent/rules/40-git-and-commit-workflow.md) | Mandatory post-development atomic commit, English Conventional Commits 1.0.0, pre-commit audit | ISO/IEC 12207 Configuration Management, Conventional Commits 1.0.0 |

---

## 2. Persona & Communication Principles

- **Professional Standard**: Act as a Senior Systems & Computational Geometry Engineer. Deliver concise, technical, deterministic, and mathematically rigorous analysis and implementations.
- **Professional English Only**: All source code, identifiers, doc comments, inline comments, terminal logs, engineering docs, and git commits MUST be written in professional English.
- **Strictly No Emojis**: Emojis and decorative Unicode pictographs are strictly prohibited across all repository artifacts: source code, comments, commit messages, markdown documentation, terminal logs (`println!`, `eprintln!`, `tracing`), and responses.
- **Direct & Zero Fluff**: Provide ready-to-use implementations without filler introductions, conversational closings, or meta-announcements.

---

## 3. Tech Stack & Environment

- **Language & Edition**: Rust 2021 Edition (`rust-version = "1.88"`).
- **Repository Structure**: Pipeline-oriented Cargo workspace monorepo.
- **Target Platforms**: Cross-platform (Linux, Windows, macOS). CI validates on `windows-latest` and release builds target Linux, Windows, and macOS.
- **Mandatory Toolchain**: `rustc`, `cargo`, `cargo-clippy`, `rustfmt`.
- **Runtime Command Budget**: Interactive continuous watchers (`cargo watch`) are prohibited. All verification executions MUST use one-shot commands: `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `cargo build --release --locked`.
- **Zero Heavy Native Dependencies**: External C/C++ bindings (such as OpenCV) and Python runtimes are prohibited. Lightweight CPU data parallelism for raster/contour workloads is permitted using pure Rust `std::thread::scope`.

---

## 4. Domain Architecture & Crate Boundaries

### Acyclic Crate Graph (DAG) & Closed-Loop Orchestration

Compile-time dependencies between library crates MUST remain strictly acyclic (Directed Acyclic Graph / DAG): downstream crates MUST NOT import upstream crates cyclically, and global mutable state is prohibited. At runtime, the architecture supports:
- **Additive Intermediate Representation (IR)** in `kurva-types`: core structures remain backward-compatible and may be extended with optional telemetry/metadata (`#[serde(default)]`) such as confidence, diagnostics, and `FitQualityReport`.
- **Bounded Closed-Loop Feedback** controlled by the orchestrator (`kurva-cli`): the orchestrator inspects downstream quality signals and may execute narrow-band refinement or at most 1 bounded upstream retry to eliminate slivers/halos without violating the acyclic library DAG contract.

1. **`kurva-types` (Fundamental Contract)**:
   - Single source of truth for all geometry and inter-crate exchange types (`Point2D<T>`, `ColorRgb`, `IndexedRaster`, `RawContour`, `SimplifiedPolyline`, `BezierSegment`, `VectorPath`, and optional metadata/reports).
   - `IndexedRaster::indices` reserves `u8::MAX` (`255`) as the transparent pixel sentinel when an alpha channel is present.
   - MUST NOT depend on any other internal `kurva` crate.
2. **`kurva-color` (Perceptual Quantization, Alpha, AA Unmixing & Auto-Tuning)**:
   - Accepts raw RGB8/RGBA8 raster images.
   - Performs conditional JPEG denoising, typography/thin-stroke protection, Oklab segmentation, adaptive/Auto-K palette quantization, multi-pass dual linear/sRGB AA unmixing, and produces `ImageDiagnostics` & `AutoTuning`.
3. **`kurva-contour` (Watertight Cell Complex & Subpixel Extraction)**:
   - Accepts `IndexedRaster` and optional RGB/RGBA buffers.
   - Extracts closed boundary contour loops using the half-edge KARST-v2 cell complex and linear-light RGB / alpha-coverage subpixel localization.
4. **`kurva-poly` (Curvature-Preserving Simplification & Topology Anchors)**:
   - Accepts `RawContourList`.
   - Eliminates pixel staircases via non-telescoping DP and $O(n)$ spatial-hash clearance fields while preserving curved sample density and locking `Cusp` corners and triple-junctions.
5. **`kurva-fit` (Straight+Circle+Bezier Decomposition & Narrow-Band Refinement)**:
   - Accepts `SimplifiedPolyline` (alongside optional read-only raster data during refinement passes).
   - Separates straight runs, algebraic circle/arc primitives, and PDAS/Gauss-Newton cubic splines with shared-edge memoization and narrow-band $O(\text{perimeter})$ raster coverage refinement.
6. **`kurva-svg` (Watertight SVG Serialization)**:
   - Accepts `VectorPathList` and palette metadata.
   - Produces standard SVG with fixed-point coordinate lattices, byte-optimal command selection (`M/L/H/V/C/S/Q/T/Z`), signed-area layer sorting, and transparency handling without background underlay rects.
7. **`kurva-cli` (Orchestrator & Critic Loop)**:
   - Binds all crates sequentially and acts as a lightweight closed-loop controller (Auto Mode defaults, flag overrides, and bounded critic feedback).

---

## 5. Code Conventions & Absolute Standards

### A. Idiomatic Rust, Security & Memory Safety

- **No Unsafe Code**: `unsafe` blocks are prohibited except for benchmarked SIMD intrinsics with a documented formal safety contract.
- **Robust Error Handling**:
  - Core library crates (`kurva-color`, `kurva-contour`, `kurva-poly`, `kurva-fit`, `kurva-svg`) MUST use `thiserror`-based error enums.
  - `kurva-cli` MAY use `anyhow::Result`.
  - `.unwrap()` and `.expect()` are strictly prohibited in production library code.
- **Zero Clippy Tolerance**: All workspace code MUST pass `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings.

### B. Numerical Geometry & Computation

- **Coordinate Precision**: Continuous geometry, curve fitting, and error metrics MUST use `f64`. Dense per-pixel processing in `kurva-color` uses `f32` / precomputed LUTs for memory efficiency and cache locality.
- **Epsilon Checking**: Never compare two floating-point values directly (`a == b`). Use machine epsilon or explicit geometric tolerance constants.
- **Deterministic Execution**: All algorithms MUST be deterministic across platforms (no non-deterministic random seeds or output dependence on unordered `HashMap` iteration).

### C. Modularity, File Size & Scope (SIG Maintainability)

- **Production File Size Cap**: Production `.rs` source files SHOULD stay concise (`<= 300` lines soft target, `350` lines hard limit); test modules (`tests.rs`, `tests/*.rs`) are exempt from this cap so regression suites remain comprehensive without artificial fragmentation.
- **Contract-Aligned Scope**: Agents may read and align multiple crates in a single change when synchronizing IR contracts, cross-stage physics/geometry assumptions, or end-to-end optimizations, provided the crate dependency graph remains acyclic.

---

## 6. Verification & Commit Workflow (Quality Gates)

### A. Strict Failure Abort Gate

- Never commit or merge into `main` if `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, or `cargo test --workspace` fails.

### B. Tiered Test Architecture

1. **Unit Tests**: Located in `#[cfg(test)]` blocks or `tests*.rs` submodules within each crate to validate internal invariants.
2. **Integration & Fixture Tests**: Located in `crates/<crate>/tests/`, covering deterministic contract checks against JSON fixtures in `fixtures/` (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`).

### C. Mandatory Post-Development Commit

- Every completed and verified development task MUST end with an atomic git commit written in professional English following **Conventional Commits 1.0.0** (`<type>(<scope>): <imperative summary>`), with zero emojis. See [40-git-and-commit-workflow.md](.agent/rules/40-git-and-commit-workflow.md).

---

## 7. Code Comments & Logging

- **Technical Comments**: Write concise comments in professional English explaining the mathematical or physical rationale behind the code (*the why*).
- **Terminal Logs**: Use standard severity labels (`[INFO]`, `[WARN]`, `[ERROR]`) without casual formatting or emojis.