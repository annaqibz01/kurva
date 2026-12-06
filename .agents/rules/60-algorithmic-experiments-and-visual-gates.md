# Algorithmic Experiments and Visual Regression Gates

All algorithmic changes across Phases 1 through 5 MUST satisfy these five mandatory operational gates before merging to `main`:

## 1. No Blind Constant Tweaking
Never modify numerical heuristics (`BASE_GRAD_THRESHOLD`, `TAU_GO`, `LAMBDA_FAIR`, quantization thresholds, or fitting tolerances) without attaching a 6-metric Pareto comparison from:

```bash
cargo run -p kurva-eval --release -- --compare crates/kurva-eval/baseline/v1_baseline.json
```

The comparison MUST prove that improving one corpus category does not increase `Oklab dE95` by more than `2.0%` on any other category.

## 2. SIG Decomposition Before Implementation
Decompose complex algorithms (`bezigon_opt`, `depixelize`, `regularity`, `gradient_fit`) upfront into pure submodules `<= 250` lines each:
- Separate math kernels, topology builders, and orchestration.
- Keep maximum control-flow nesting depth `<= 4`.
- Enforce `#![forbid(unsafe_code)]`, `thiserror` error types, and no bare `unwrap()`/`expect()` outside `#[cfg(test)]`.

## 3. Four Mandatory Mathematical Test Invariants
Every new geometry or evaluation module MUST include deterministic unit tests covering:
1. **Reversal Equivariance**: Reversing contour or control-point order yields bit-identical mirrored curves or negated signed areas with identical unsigned coverage.
2. **Watertightness**: Every half-edge pairs cleanly with its twin with zero topological leaks.
3. **Cross-OS Determinism**: Use canonical sorting or `BTreeMap`/`BTreeSet`; zero `HashMap` iteration-order dependencies.
4. **Finite Guards & Iteration Caps**: Validate inputs with `is_finite()` and enforce explicit bounded loop/recursion caps (CWE-835).

## 4. Additive IR Contract Compatibility
Any future field added to `kurva-types` MUST use `#[serde(default)]` and pass all `fixtures/*.json` serialization tests before downstream crates are modified.

## 5. One Algorithmic Hypothesis per Branch (`--no-ff`) & CI Quality Gates
Isolate color, simplification, and curve-fitting experiments on dedicated feature branches (`feat/<hypothesis>`). Any hypothesis failing the Pareto gate can be reverted cleanly without polluting `main`.

Every branch in Phases 1–5 MUST pass all three workspace checks before committing or merging to `main`:
- `cargo fmt --all -- --check` (zero formatting diffs)
- `cargo clippy --workspace --all-targets --quiet -- -D warnings` (zero warnings)
- `cargo test --workspace` (all unit and integration tests passing)
