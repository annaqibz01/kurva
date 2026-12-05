# 00. Governance, Language, and Engineering Communication

Aligned with **ISO/IEC 12207** (Software Lifecycle Processes) and **ISO/IEC 25010** (Functional Suitability and Maintainability).

## 1. Mandatory Professional English

- All source code identifiers, type names, trait/function signatures, doc comments (`///`, `//!`), and inline comments MUST be written in clear, idiomatic, professional English.
- All repository engineering rules, configuration scripts, terminal log messages, git commit messages, and pull request descriptions MUST be written in professional English.
- Keep technical terminology consistent with the `kurva` domain (computational geometry, Oklab color science, half-edge planar maps, cubic Bezier fitting, fixed-point SVG grammar).

## 2. Strictly Zero-Emoji Policy

- Emojis, Unicode pictographs, and decorative symbols are strictly prohibited across all repository artifacts:
  - Source files (`.rs`, `.js`, `.sh`, `.ps1`, `.yml`, `.toml`)
  - Comments, docstrings, and test assertions
  - Terminal outputs (`println!`, `eprintln!`, `console.log`, `tracing`)
  - Markdown documentation (`.agents/rules/*.md`, `README.md`)
  - Git commit messages, branch names, and PR descriptions
- Use standard ASCII severity tags for terminal diagnostics: `[INFO]`, `[WARN]`, `[ERROR]`.

## 3. Technical Commenting & Documentation Integrity

- Write concise comments that explain **the why**: mathematical invariants, numerical stability constraints, geometric edge cases, safety contracts, and performance complexity bounds. Do not write redundant comments that merely restate obvious syntax.
- Preserve all existing accurate comments and docstrings unrelated to your changes unless explicitly instructed to update or translate them.

## 4. Single Source of Truth

- `.agents/rules/*.md` is the single authoritative source of truth for engineering governance, coding standards, security controls, verification gates, and commit policy in the `kurva` workspace.
- Keep `.agents/rules/*.md` and [README.md](../../README.md) consistent whenever architectural boundaries or verification commands change.
