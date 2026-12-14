# Contributing & Version Control Workflow (`robot-intel`)

This repository enforces a structured local Git and `uv` research workflow so that every benchmark metric, promoted model checkpoint, and LaTeX paper table is cryptographically tied to exact code and dependency versions.

## 1. Branching Model
- `master`: Always green (`ruff check`, `pytest`, and `paper/main.pdf` build cleanly).
- `feat/<topic>`: New model/runtime capabilities or overnight tooling.
- `fix/<topic>`: Bug fixes and numerical/runtime regressions.
- `exp/<campaign>`: Overnight campaign definitions and verified result summaries.
- `paper/<section>`: Manuscript updates and auto-synced figure/table refreshes.

## 2. Conventional Commits
All commits are validated by `.githooks/commit-msg`:
```text
<type>(<optional-scope>): <short imperative summary>
```
Allowed types: `feat`, `fix`, `perf`, `exp`, `paper`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`.

Examples:
- `fix(async-runtime): normalize DA-CoFlow candidate scoring into [-1, 1]`
- `perf(cpu-compressor): pack fp16/int8 wire transport with GPU dequantization`
- `exp(overnight): promote CoFlow-Zip-Joint PushT champion (54.7% SR)`
- `paper(main): unify IEEEtran journal manuscript with auto-synced tables`

## 3. Experiment & Champion Tagging
- Overnight campaigns record `git_sha`, `git_dirty`, `uv_lock_sha256`, and `config_sha256` inside every JSON artifact via `robot_intel.provenance.capture_provenance()`.
- Promoted champions can be tagged with annotated Git tags:
  - `exp/<campaign>/<trial_id>`
  - `champion/<benchmark>/<trial_id>`

## 4. Installing Local Git Hooks & `uv` Environment
```powershell
uv sync
uv run python scripts/install_git_hooks.py
uv run robot-intel doctor
uv run robot-intel provenance
```

For CPU-only machines:
```powershell
uv sync --no-group cu128 --group cpu
```

For containerized runs via `wslc`:
```powershell
.\scripts\wslc.ps1 build
.\scripts\wslc.ps1 doctor
.\scripts\wslc.ps1 test
```
