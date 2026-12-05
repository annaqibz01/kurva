# 40. Git Workflow and Standardized Commit Policy

Aligned with **ISO/IEC 12207** (Configuration Management) and **Conventional Commits 1.0.0**.

## 1. Mandatory Post-Development Commit Rule

- Every completed and verified development task MUST be finalized with a clean, atomic git commit before concluding the task (unless the user explicitly instructs to leave changes uncommitted).
- Never commit unverified code. All gates defined in `30-rust-quality-and-verification.md` (`fmt`, `check`, `clippy`, `test`) MUST pass prior to committing.
- Never include unrelated files, temporary scratch outputs, `.env` files, or secrets in a commit.

## 2. English Conventional Commits Standard

- Every commit message MUST be written strictly in **professional English** and contain **zero emojis**.
- Follow the Conventional Commits 1.0.0 structure:

```text
<type>(<scope>): <imperative lowercase summary>

<optional body explaining what changed and why, wrapped at 72 chars>
```

### Allowed Types

- `feat`: New capability, pipeline stage behavior, or CLI option
- `fix`: Bug fix, numerical edge-case correction, or security/panic fix
- `refactor`: Structural improvement without changing external behavior (e.g., SIG unit size reduction)
- `perf`: Algorithmic or memory efficiency improvement
- `docs`: Documentation, `README.md`, `agent-rules.md`, or `.agent/rules/` updates
- `test`: Adding or updating unit, integration, or fixture tests
- `chore`: Maintenance, dependency updates, or repository hygiene
- `build`: Cargo workspace or build configuration changes
- `ci`: `.github/workflows/` changes
- `style`: Formatting-only changes (`rustfmt`) with no semantic effect
- `revert`: Reverting a previous commit

### Allowed Scopes

- Crate scopes: `types`, `color`, `contour`, `poly`, `fit`, `svg`, `cli` (comma-separated when spanning tightly coupled crates, e.g., `fit,svg`)
- Cross-cutting scopes: `rules`, `docs`, `ci`, `release`, `workspace`, `context`

### Subject & Body Rules

- Subject line MUST be `<= 72` characters, written in imperative mood (`add`, `fix`, `enforce`, `refactor`), lowercase after the colon, with no trailing period.
- Body (recommended for non-trivial changes) explains *what* changed and *why* (including architectural, SIG, ISO, or security rationale).

## 3. Pre-Commit Checklist

1. Run `git status -sb` and `git diff --cached` to confirm only intended changes are staged.
2. Confirm zero non-English text in modified/added code, comments, and commit message.
3. Confirm zero emojis across staged diffs and the commit message.
4. Confirm all verification commands (`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) passed on the final working tree.
5. Execute `git commit` with a compliant English Conventional Commit message and verify clean state with `git status -sb`.
