## Summary

<!-- Describe what this pull request changes and why. -->

## Related Issue

<!-- Link any related issue, e.g. Fixes #123 -->

## Type of Change

- [ ] `feat`: New feature or pipeline capability
- [ ] `fix`: Bug fix or numerical/geometric edge-case fix
- [ ] `perf`: Performance or output size improvement
- [ ] `refactor`: Structural improvement without changing external behavior
- [ ] `docs`: Documentation or community standards update
- [ ] `ci` / `build`: Workflow, installer, or build configuration change
- [ ] `test`: Test coverage or fixture additions

## Verification Checklist

- [ ] Developed on a dedicated `<type>/<short-topic>` branch (not `main`)
- [ ] `cargo fmt --all -- --check` passed
- [ ] `cargo check --workspace --all-targets` passed
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passed
- [ ] `cargo test --workspace` passed
- [ ] `cargo build --release --locked` passed (if binaries, performance, or packaging changed)
- [ ] Code, comments, and commit messages are in professional English with zero emojis
- [ ] No `unsafe` code or production `.unwrap()` / `.expect()` introduced in library crates

## Contributor License Agreement

- [ ] I have read and agree to the [Contributor License Agreement (CLA)](CLA.md)
