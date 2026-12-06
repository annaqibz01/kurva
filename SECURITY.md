# Security Policy

## Supported Versions

Security updates and vulnerability patches are provided for the current release series:

| Version | Supported |
| --- | --- |
| 2.0.x | Yes |
| < 2.0.0 | No |

## Security Architecture

`kurva` processes untrusted raster images (PNG and JPEG) and emits standalone SVG documents. Key built-in hardening controls include:

- **100% Safe Rust**: `#![forbid(unsafe_code)]` is enforced across workspace crates.
- **Bounded Memory and Arithmetic**: Image dimensions, buffer allocations, palette sizes, and loop iterations are validated with checked arithmetic and hard upper bounds to mitigate integer overflows and denial-of-service risks.
- **Sanitized SVG Output**: Coordinates and path commands are emitted deterministically through a strict fixed-point ASCII writer (`kurva-svg`) without raw unvalidated string interpolation.
- **Reproducible Builds**: Release binaries are built from the committed `Cargo.lock` using `--locked` with SHA-256 checksums (`SHA256SUMS.txt`).

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Instead, report vulnerabilities privately through one of the following channels:

1. **GitHub Security Advisories** (preferred): Use the "Report a vulnerability" button in the repository's **Security** tab (`https://github.com/annaqibz01/kurva/security/advisories/new`).
2. **Email**: Send details to `nagibmnagib01@gmail.com` with the subject `[SECURITY] kurva vulnerability report`.

Please include as much of the following as possible:

- Affected `kurva` version (`kurva --version`) and OS/architecture
- Reproduction steps or a minimal proof-of-concept input file
- Observed impact (crash, panic, excessive memory/CPU usage, malformed SVG output, etc.)

You can expect an initial acknowledgment within 72 hours and coordinated disclosure once a fix is verified and released.
