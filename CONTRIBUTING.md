# Contributing & Version Control Workflow (`reflex-flow`)

This repository enforces a reproducible Git and `uv` research workflow linking every benchmark artifact and LaTeX manuscript build to verified code and lockfile digests.

## 1. Branching Model
- `master`: Clean green state (`ruff check`, `mypy`, `pytest`, and `paper/main.pdf` build without errors or undefined references).
- `feat/<topic>`, `fix/<topic>`, `exp/<campaign>`, `paper/<section>`: Topic branches for development and experiments.

## 2. Conventional Commits
All commits are validated locally by `.githooks/commit-msg`:
```text
<type>(<optional-scope>): <short imperative summary>
```
Allowed types: `feat`, `fix`, `perf`, `exp`, `paper`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`.

## 3. Reproducibility & Provenance
- Every training/benchmark summary records `git_sha`, `git_dirty`, `uv_lock_sha256`, and `config_sha256` via `reflex_flow.provenance.capture_provenance()`.
- Do not commit large model checkpoints or media binaries (`*.pt`, `*.safetensors`, `*.mp4`, or files $> 25\,\text{MB}$); `.githooks/pre-commit` enforces size and `ruff check` hygiene.

## 4. Verification Before Pushing
```powershell
uv run ruff check src scripts tests
uv run pytest -q
.\scripts\wslc.ps1 test
uv run python scripts/paper.py --all --check
```
