# 20. International Security, Safety, and Supply-Chain Standards

Aligned with **ISO/IEC 27001** (Information Security Controls, Annex A.8.28 Secure Coding), **ISO/IEC 27034** (Application Security), **ISO/IEC 5055** (Security & Reliability Measures), **OWASP ASVS**, **NIST SSDF (SP 800-218)**, **CWE Top 25**, and **SLSA**.

## 1. Memory Safety & Panic-Free Production Code (CWE-119, CWE-787, CWE-248)

- **Zero `unsafe` Code**: `unsafe` blocks are strictly prohibited across the workspace (`#![forbid(unsafe_code)]` preferred), unless explicitly approved for benchmarked SIMD intrinsics with a documented formal safety contract.
- **Zero Production Panics**:
  - Never call `.unwrap()`, `.expect()`, or perform unchecked slice indexing on untrusted indices/dimensions in library crates (`kurva-types`, `kurva-color`, `kurva-contour`, `kurva-poly`, `kurva-fit`, `kurva-svg`).
  - Library crates MUST return typed error enums implemented with `thiserror`.
  - `kurva-cli` MAY use `anyhow::Result` at the application boundary while preserving structured diagnostic errors.

## 2. Untrusted Raster & Geometry Input Hardening (OWASP ASVS V5, CWE-20, CWE-190, CWE-400, CWE-789)

- **Integer Overflow & Allocation Guards**:
  - Treat all incoming PNG/JPEG headers, dimensions, palette sizes, and contour counts as untrusted input.
  - Compute buffer sizes (`width * height * channels`) using checked arithmetic (`checked_mul`, `checked_add`) and validate bounds before allocating memory.
  - Guard against `TRANSPARENT_INDEX` (`u8::MAX` = `255`) collisions when quantizing alpha-enabled rasters (`1..=255` palette indices).
- **Numerical & Loop Termination Guards**:
  - Validate that intermediate geometric coordinates and solver outputs remain finite (`is_finite()`); reject or clamp degenerate `NaN`/`Inf` states cleanly.
  - Enforce hard upper bounds on iterative optimization, curve fairing, and critic feedback retries (maximum 1 bounded retry in `kurva-cli`) to prevent unbounded CPU loops (CWE-835).

## 3. SVG Output Safety & Injection Prevention (OWASP XSS, CWE-79)

- Emit SVG documents using the fixed-point deterministic writer (`kurva-svg`) with strictly validated numeric/ASCII path commands (`M/L/H/V/C/S/Q/T/Z`) and sanitized attributes.
- Never interpolate unvalidated external strings raw into XML/SVG attributes or element bodies.

## 4. Filesystem & CLI Path Safety (CWE-22, CWE-78)

- Construct and validate filesystem paths exclusively via `std::path::Path` and `PathBuf`.
- Never invoke shell commands with unsanitized user-supplied paths or filenames.

## 5. Supply-Chain & Credential Hygiene (NIST SSDF PW.4, SLSA, ISO/IEC 27001)

- Keep `Cargo.lock` committed and build release artifacts with `--locked` (`cargo build --release --locked`).
- Minimize dependency surface area; prohibit unvetted build scripts (`build.rs`) or native C/C++ toolchains.
- Never hardcode or commit API keys, tokens, credentials, private keys, or `.env` secrets in source files, tests, fixtures, or logs.
