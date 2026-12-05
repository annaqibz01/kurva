# 40. Git Workflow and Standardized Commit Policy

Aligned with **ISO/IEC 12207** (Configuration Management) and **Conventional Commits 1.0.0**.

## 1. Branching and Merge Policy

- **Direct Development on `main` Prohibited**: Never commit or develop directly on the `main` branch.
- **Dedicated Task Branches**: Every development task (features, bug fixes, refactors, performance work, documentation, CI/CD, or rule updates) MUST be performed on a dedicated branch created from `main` using a descriptive `<type>/<short-topic>` name (e.g., `feat/arc-fitting`, `fix/jpeg-halo`, `perf/poly-simplify`, `docs/branch-policy`, `ci/release-installers`).
- **Non-Fast-Forward Merge (`--no-ff`)**: Once all verification gates pass on the task branch, switch to `main` and merge using `git merge --no-ff <branch>` with an English Conventional Commit merge message so the branch history remains explicit and auditable.
- **Post-Merge Branch Cleanup**: Immediately after a successful `--no-ff` merge into `main`, delete the merged task branch locally (`git branch -d <branch>`) and remotely if it was pushed (`git push origin --delete <branch>`).

## 2. Mandatory Post-Development Commit Rule

- Every completed and verified development task MUST be finalized with a clean, atomic git commit on its dedicated branch and merged to `main` via `--no-ff` before concluding the task (unless the user explicitly instructs to leave changes uncommitted).
- Never commit unverified code. All gates defined in `30-rust-quality-and-verification.md` (`fmt`, `check`, `clippy`, `test`) MUST pass prior to committing and merging.
- Never include unrelated files, temporary scratch outputs, `.env` files, or secrets in a commit.

## 3. English Conventional Commits Standard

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
- `docs`: Documentation, `README.md`, or `.agents/rules/` updates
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

## 4. Pre-Commit and Merge Checklist

1. Confirm you are working on a dedicated `<type>/<short-topic>` branch and NOT on `main`.
2. Run `git status -sb` and `git diff --cached` to confirm only intended changes are staged.
3. Confirm zero non-English text in modified/added code, comments, and commit message.
4. Confirm zero emojis across staged diffs and the commit message.
5. Confirm all verification commands (`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) passed on the final working tree.
6. Execute `git commit` with a compliant English Conventional Commit message on the task branch.
7. Switch to `main`, run `git merge --no-ff <branch>` with an English Conventional Commit message, delete the merged branch (`git branch -d <branch>`), and verify clean state with `git status -sb`.
