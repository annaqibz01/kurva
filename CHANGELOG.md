# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project attribution and third-party dependency `NOTICE` file included in the repository and release packages.
- Native OS setup installers in the release workflow: NSIS setup wizard (`-setup.exe`) for Windows, `.deb` package for Linux, and `.pkg` installer for macOS.
- Open-source community standards: `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `ACCESSIBILITY.md`, GitHub issue templates, and pull request template.
- Dependabot configuration (`.github/dependabot.yml`) for weekly `cargo` and `github-actions` updates.
- Engineering governance rules for branch-per-task `--no-ff` workflow and Semantic Versioning release tagging.

### Changed

- Transitioned project licensing from `MIT OR Apache-2.0` to dual licensing under `AGPL-3.0-only` (`LICENSE-AGPL-3.0`) and a Commercial License (`LICENSE-COMMERCIAL`).
- Added scale-aware small-component speckle absorption (`4-12 px`) in `kurva-color` while preserving protected thin strokes, valleys, and high-contrast micro-dots.
- Omitted redundant dominant background `<path>` emission in `kurva-svg` when a full-canvas `<rect>` underlay is emitted on multi-layer SVGs.

## [1.0.0] - 2026-12-05

### Added

- Standalone `kurva` CLI with default Auto Mode (`CrispLogoText`, `NoisyJpegLogo`, `DetailedIllustration`, `PixelSharp`) and bounded 1-retry critic loop.
- Modular 7-crate pure safe Rust workspace (`kurva-types`, `kurva-color`, `kurva-contour`, `kurva-poly`, `kurva-fit`, `kurva-svg`, `kurva-cli`) with `#![forbid(unsafe_code)]`.
- Oklab perceptual quantization, `Auto-K` palette discovery, conditional JPEG de-ringing, dual linear/sRGB anti-aliasing unmixing, and RGBA transparency support.
- Watertight multi-material contour extraction, $O(n)$ spatial-hash polyline simplification, algebraic circle/arc + cubic Bezier fitting, and fixed-point SVG grammar optimization.
- Multi-OS CI matrix with MSRV `1.88` verification and automated GitHub Releases with SHA-256 checksums.

[Unreleased]: https://github.com/annaqibz01/kurva/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/annaqibz01/kurva/releases/tag/v1.0.0
