# robot-intel

Heterogeneous **off-GPU visual compression** (`CoFlow-Zip`, `OmniRepDW`, `DenseResNet18`) and **GPU rectified-flow manipulation** (`CoFlow`, `AnchorFlow`, `DA-CoFlow-Infer`, `MeanFlow-EX`, training-free VLA compression) research platform built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot), engineered for reproducible local training, closed-loop simulation (`PushT-v0`, `Meta-World MT10`, `AlohaTransferCube-v0`, `AlohaInsertion-v0`, `LIBERO-40`), Champion--Challenger campaigns, OpenVINO~2026 CPU/iGPU/NPU acceleration, and arXiv/IEEE LaTeX publication under an 8 GB consumer VRAM envelope.

---

## Core Architecture

1. **Off-GPU Visual Compression (`CoFlow-Zip`)** (`src/robot_intel/coflow/compressors/`, `codecs/`):
   - Offloads visual encoding strictly off the discrete GPU ($0\,\text{MB}$ dGPU vision VRAM) onto host CPU, integrated GPU, or NPU via structurally reparameterized depthwise encoders (`RepDW`, `PRISM-RepDW`, `OmniRepDW`, `DenseRepViT`) and ImageNet-1K pretrained `DenseResNet18`.
   - Emits compact `int8`, hybrid FP16-keypoint/`int8`-grid, or predictive I/P-frame `DeltaCodec-P4` wire packets ($381\text{--}3{,}330\,\text{B}$/frame; up to $202.8\times$ GPU training VRAM reduction and $686\times\text{--}2{,}420\times$ wire compression).
2. **Rectified-Flow, AnchorFlow, & VLA Policies** (`src/robot_intel/coflow/policies/`, `runtimes/`, `trainers/`):
   - `CoFlow` ($22.1\text{M}$), `CoFlow-PP` ($5.68\text{M}$), `LatentCoFlowPolicy` ($11\text{M}\text{--}29\text{M}$), and `CoFlowDensePolicy` / `AnchorFlow` ($11.4\text{M}\text{--}162.9\text{M}$) with boundary-safe hybrid $0.8\,\mathrm{LN}{+}0.2\,\mathcal{U}$ scheduling and exact-interval `MeanFlow-EX` ($1$-NFE) distillation.
   - `DA-CoFlow-Infer`: gradient-free normalized $[-1, 1]$ dispersion-adaptive chunk selection; zero-copy OpenVINO~2026 runtimes (`ov_cpu_*`, `ov_igpu`, `ov_npu`, `full_ov`) and asynchronous C++ `start_async()` overlap.
   - `SmolVLACPUCompressorPatch`: training-free position-preserving SVD + `int8`/`int4` token transport compression for $450\text{M}$ SmolVLA on Full LIBERO-40.
3. **Champion--Challenger Experiment Campaigns** (`src/robot_intel/campaigns/`):
   - Declarative YAML campaigns (`configs/campaigns/`) with bottleneck-aware adaptive proposal (`AdaptiveUpgradeProposer`), atomic JSON/JSONL ledgers, fault isolation, 10k-permutation Holm--Bonferroni significance gates, and provenance capture.
4. **Canonical LaTeX Manuscript & Zero-Drift Sync** (`paper/main.tex`, `src/robot_intel/paper/`):
   - Preprint `\documentclass[journal]{IEEEtran}` paper with auto-synced tables (`paper/generated/`), vector figures (`paper/figures/`), font checks, and self-contained arXiv tarball packaging (`scripts/paper.py --arxiv`).

---

## Quickstart (`uv` + Git + `wslc` + Paper)

### 1. Environment Setup (`uv` with CUDA 12.8 or CPU Fallback)
```powershell
# Consumer NVIDIA GPU (Windows / Linux; cu128, openvino, and dev are default uv groups):
uv sync

# CPU-only workstation fallback:
uv sync --no-group cu128 --group cpu

# Install local Git hooks (ruff pre-commit, Conventional Commits, pytest/LaTeX pre-push):
uv run python scripts/setup_env.py --install-hooks

# Verify CUDA GPU, PyTorch, OpenVINO devices, MuJoCo, LaTeX, and Git provenance:
uv run robot-intel doctor
uv run robot-intel provenance
```

### 2. WSL Container Workflow (`wslc`)
The project ships a `wslc`-ready [Containerfile](Containerfile) (`ubuntu:24.04` + `/opt/venv` + `MUJOCO_GL=egl`) isolated from host `.venv/` bind-mounts:
```powershell
# Build the wslc image:
.\scripts\wslc.ps1 build

# Verify CUDA GPU, EGL rendering, OpenVINO CPU, and bind-mounted workspace:
.\scripts\wslc.ps1 doctor
.\scripts\wslc.ps1 test
.\scripts\wslc.ps1 lint

# Or invoke wslc directly:
wslc run --rm --gpus all -v "${PWD}:/workspace" -w /workspace robot-intel:latest doctor
```
> **OpenVINO targets under `wslc`:** Discrete CUDA GPU acceleration, MuJoCo `egl` simulation rendering, and OpenVINO `CPU` run inside `wslc`; Intel `iGPU` OpenCL and `NPU` graph compilation (`GRAPH_COMPILER_DISABLED` in the WSL Level-Zero shim) require running on the native Windows host.

### 3. Training, Evaluation, Campaigns & Statistics
```powershell
# Baseline benchmark evaluation & training:
uv run robot-intel eval --config configs/benchmarks/pusht_diffusion.yaml --mode fast
uv run robot-intel train --config configs/benchmarks/pusht_diffusion.yaml --data-fraction 0.10 --steps 2000

# Unified CoFlow-Dense / AnchorFlow / Baseline training & evaluation CLIs:
uv run python scripts/train.py --help
uv run python scripts/evaluate.py --help

# Fast (<2 min) smoke Champion-Challenger campaign:
uv run robot-intel campaign run --campaign configs/campaigns/smoke.yaml

# Permutation tests (10k iters), Holm-Bonferroni FWER, and failure forensics:
uv run python scripts/analyze.py --suite all --failure-forensics --out results/dense_sota/sota_dense_stats.json
```

### 4. Synchronize, Build, Audit, and Package Paper for arXiv
```powershell
uv run python scripts/paper.py --all --arxiv
```
This regenerates figures (`paper/figures/`), syncs tables/provenance macros (`paper/generated/`), builds and checks `paper/main.pdf` (`0` undefined refs/cites, `<= 6pt` overfull limit), audits `pdffonts` (zero Type-3 fonts), renders `page_*.png` previews, and produces a verified self-contained `paper/arxiv_submission.tar.gz` (compiling it cleanly in an isolated temp directory without `bibtex`).

### 5. Lint, Type Check, and Automated Tests
```powershell
uv run ruff check src scripts tests
uv run mypy src/robot_intel/cli.py src/robot_intel/env_paths.py src/robot_intel/provenance.py src/robot_intel/campaigns src/robot_intel/paper src/robot_intel/coflow/runtimes src/robot_intel/coflow/core src/robot_intel/coflow/codecs
uv run pytest -v
```

---

## License & Citation
Released under the [Apache-2.0 License](LICENSE) (see [NOTICE](NOTICE) for third-party component notices). Citation metadata is provided in [CITATION.cff](CITATION.cff).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the local Git branching model, Conventional Commits specification, and experiment tagging conventions.
