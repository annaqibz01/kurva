# Contributing to kurva

Thank you for your interest in contributing to `kurva`. By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Prerequisites

- Rust toolchain `1.88` or newer (2021 Edition; MSRV `1.88` is enforced in CI)
- Standard components: `rustfmt` and `clippy`

Verify your local toolchain:

```bash
rustc --version
cargo fmt --version
cargo clippy --version
```

## Workspace Architecture

`kurva` is structured as an acyclic library DAG rooted at `kurva-types`:

```text
kurva-types -> kurva-color -> kurva-contour -> kurva-poly -> kurva-fit -> kurva-svg -> kurva-cli
```

Detailed engineering governance, SIG maintainability thresholds, security controls, and verification standards live in `.agents/rules/`:

- `.agents/rules/00-governance-and-language.md`
- `.agents/rules/10-iso-25010-and-sig-maintainability.md`
- `.agents/rules/20-international-security-standards.md`
- `.agents/rules/30-rust-quality-and-verification.md`
- `.agents/rules/40-git-and-commit-workflow.md`

## Branching and Pull Request Workflow

1. **Never develop directly on `main`**. Create a dedicated branch from `main` using a descriptive `<type>/<short-topic>` name:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-change
   ```
2. Keep changes focused and atomic.
3. Follow the **professional English** and **zero-emoji** policy across code, comments, documentation, commit messages, and PR descriptions.
4. Preserve `#![forbid(unsafe_code)]`, checked arithmetic on untrusted image dimensions, finite-number guards, and typed `thiserror` error returns in library crates (no `.unwrap()` or `.expect()` in production paths).
5. Run all mandatory one-shot verification gates before committing:
   ```bash
   cargo fmt --all -- --check
   cargo check --workspace --all-targets
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
   For changes affecting CLI binaries, optimization paths, or release packaging, also verify:
   ```bash
   cargo build --release --locked
   ```
6. Write commit messages following **Conventional Commits 1.0.0** in imperative English (e.g., `fix(color): guard alpha threshold underflow`, `feat(fit): tighten arc residual tolerance`).
7. Open a pull request against `main`. Maintainers merge verified branches using `--no-ff` and delete the source branch after merging.

## Reporting Bugs and Requesting Features

- For bugs or visual tracing regressions, use the **Bug Report** issue template and attach sample inputs, expected vs. actual output, and `-v` telemetry logs where possible.
- For feature proposals or pipeline enhancements, use the **Feature Request** issue template.
- For security vulnerabilities, please follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Licensing & CLA

By contributing to this project, you agree to the [Contributor License Agreement](CLA.md). Your contributions will be licensed under the [GNU Affero General Public License v3.0](LICENSE-AGPL-3.0) (`AGPL-3.0-only`) and may also be distributed by the copyright holder (`annaqibz01`) under the terms of the [Commercial License](LICENSE-COMMERCIAL).
