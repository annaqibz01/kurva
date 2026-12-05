# 30. Rust Quality Gates and Verification Protocol

Aligned with **ISO/IEC 25010** (Testability & Functional Correctness) and **ISO/IEC 12207** (Verification & Validation Processes).

## 1. Mandatory One-Shot Verification Gates

- Interactive continuous watchers (`cargo watch`) are prohibited. Execute all checks as deterministic one-shot commands.
- Before marking any development task complete or committing changes, ALL of the following gates MUST pass with zero errors and zero warnings:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

- When changes affect CLI binaries, optimization paths, memory layout, or release packaging, also verify:

```bash
cargo build --release --locked
```

## 2. Tiered Test Architecture

1. **Unit Tests (`#[cfg(test)]` / `tests*.rs`)**:
   - Verify internal invariants, edge cases (degenerate contours, zero-area loops, `NaN`/`Inf` guards, epsilon tolerances, checked overflow handling), and mathematical properties per crate.
2. **Integration & Contract Fixture Tests (`crates/*/tests/`)**:
   - Verify deterministic stage-to-stage IR serialization and contract stability against JSON fixtures in `fixtures/` (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`).
   - Verify end-to-end raster-to-SVG rendering, alpha transparency handling, and CLI argument/preset behavior in `kurva-cli/tests/`.

## 3. Workspace Context Synchronization

- When adding, removing, or renaming source files, crates, or root engineering contracts, run `node generate-context.js` to verify that `directory-tree.txt` and `contexts/` regenerate cleanly (these generated files remain gitignored).
- Ensure CI compatibility across Linux (`ubuntu-latest`), Windows (`windows-latest`), and macOS (`macos-latest`) targets as well as MSRV `1.88` (enforced in `.github/workflows/ci.yml`) without OS-specific path separators or platform-only assumptions.
