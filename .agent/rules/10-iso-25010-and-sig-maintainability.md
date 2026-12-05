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

## 3. Performance & Memory Efficiency (ISO/IEC 25010 Performance Efficiency)

- Prefer $O(n)$ or spatial-hash / narrow-band algorithms over naive $O(n^2)$ geometric scans.
- Respect workspace non-functional targets: fast-path logo conversion (`<= 150 ms`), complex closed-loop refinement (`<= 400 ms`), and bounded peak RSS (`<= 120 MB` at `2048x2048`).
- Zero heavy native dependencies: no C/C++ FFI bindings (e.g., OpenCV) and no Python runtime dependencies. Lightweight CPU data parallelism MUST use pure safe Rust (`std::thread::scope`).
