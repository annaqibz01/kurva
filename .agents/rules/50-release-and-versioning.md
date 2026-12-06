# 50. Release Tagging and Semantic Versioning Policy

Aligned with **Semantic Versioning 2.0.0** (`MAJOR.MINOR.PATCH`) and **ISO/IEC 12207** (Release Management).

## 1. Version Increment Criteria (`vMAJOR.MINOR.PATCH`)

- **MAJOR (`X.0.0`)**: Breaking changes that are not backward-compatible:
  - Breaking CLI flag removals, renames, or incompatible output contract changes.
  - Breaking public API or intermediate representation (`kurva-types`) schema changes across workspace crates.
  - Minimum Supported Rust Version (MSRV) bumps that drop previously supported toolchains, or major architectural overhauls.
- **MINOR (`X.Y.0`)**: Backward-compatible new capabilities and significant quality upgrades:
  - New CLI flags, presets, or supported input/output formats.
  - Meaningful algorithmic upgrades (e.g., color unmixing, contour localization, arc/Bezier fitting, SVG optimization) or new release packaging targets.
  - Deprecating (without yet removing) existing public interfaces.
- **PATCH (`X.Y.Z`)**: Backward-compatible fixes and maintenance releases:
  - Bug fixes, numerical stability corrections, and panic/overflow/security fixes.
  - Performance or SVG byte-size optimizations that preserve CLI and public API compatibility.
  - Installer fixes, CI/CD release packaging fixes, or dependency security updates.

## 2. Files to Update Before Tagging

Every release tag `vX.Y.Z` MUST be preceded by a dedicated `chore/release-vX.Y.Z` branch merged to `main` via `--no-ff`. Update the following files according to the bump level:

| File | Required For | What to Update |
| --- | --- | --- |
| `Cargo.toml` | MAJOR, MINOR, PATCH | `[workspace.package].version = "X.Y.Z"` (propagates to all 7 workspace crates) |
| `Cargo.lock` | MAJOR, MINOR, PATCH | Refresh workspace crate entries by running `cargo check --workspace` |
| `crates/kurva-cli/tests/cli_test.rs` | MAJOR, MINOR, PATCH | Update `--version` assertion if hardcoded instead of reading `CARGO_PKG_VERSION` |
| `.github/workflows/release.yml` | MAJOR, MINOR, PATCH | Update `workflow_dispatch.inputs.tag.default` to `"vX.Y.Z"` |
| `packaging/windows/kurva.nsi` | MAJOR, MINOR, PATCH | Update fallback `!define VERSION "X.Y.Z"` for local NSIS builds |
| `README.md` | MAJOR (or CLI/API/architecture changes) | Update CLI/API usage, architecture, or reference benchmarks when changed (badges and release links stay evergreen) |
| `SECURITY.md` | MAJOR, MINOR | Update the Supported Versions table (e.g., `1.1.x` or `2.0.x`) |
| `CHANGELOG.md` (if present) | MAJOR, MINOR, PATCH | Record categorized release notes under `[X.Y.Z]` |

## 3. Release Tagging and Verification Protocol

1. On a dedicated `chore/release-vX.Y.Z` branch, apply the version updates from Section 2 and run all mandatory verification gates (`fmt`, `check`, `clippy`, `test`, and `cargo build --release --locked`).
2. Commit on the branch (`chore(release): prepare vX.Y.Z`), merge to `main` with `--no-ff`, delete the release branch, and push `main` to `origin`.
3. Create an annotated tag on `main` and push it to trigger `.github/workflows/release.yml`:

```bash
git tag -a vX.Y.Z -m "Release kurva vX.Y.Z"
git push origin vX.Y.Z
```

4. Verify that the `Release` GitHub Actions workflow completes cleanly for all targets (`windows-x86_64`, `linux-x86_64`, `macos-aarch64`) and attaches portable archives, native installers (`-setup.exe`, `.deb`, `.pkg`), and `SHA256SUMS.txt`.
