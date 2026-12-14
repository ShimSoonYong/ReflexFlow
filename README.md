# robot-intel

Heterogeneous **CPU-based visual compressor** and **GPU-based robot intelligence** (`CoFlow`, `DA-CoFlow-Infer`, `CoFlow-Zip`, and training-free VLA token compression) research platform built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot), engineered for reproducible local training, closed-loop simulation, overnight Champion--Challenger upgrading, and formal LaTeX publication on a single consumer GPU (**NVIDIA GeForce RTX 5070 Laptop, 8 GB VRAM**).

---

## Core Architecture

1. **CPU Visual Compression (`CoFlow-Zip` & Training-Free Encoders)** (`src/robot_intel/coflow/cpu_compressor.py`):
   - Compresses raw RGB observations ($96\text{p}\text{--}480\text{p}$) strictly on the host CPU ($0\,\text{MB}$ GPU vision VRAM) into compact packed `fp16` / `int8` wire packets ($256\,\text{B}\text{--}4.6\,\text{KB}$/frame; up to $202.8\times$ GPU VRAM reduction and $686\times$ PCIe payload reduction).
   - Supports training-free spectral/wavelet encoders (`tf_dct`, `tf_haar`, `tf_frozen_r18`), learned asymmetric depthwise-separable encoders (`coflow_zip`, `coflow_zip_kd`), and Stage-AB end-to-end joint alignment (`train_joint_coflow_zip`) with photometric/spatial-jitter augmentation.
2. **GPU Rectified-Flow & VLA Policies** (`src/robot_intel/coflow/latent_policy.py`, `model.py`, `perceiver_flow.py`, `vla_cpu_compress.py`):
   - `CoFlow` ($22.1\text{M}$) & `CoFlow-PP` ($5.68\text{M}$) coordinate-aware rectified-flow policies with hybrid $0.8\,\mathrm{LN}{+}0.2\,\mathcal{U}$ boundary-safe schedules and $1$-NFE inference ($\sim 500\,\text{Hz}$ GPU / $719.5\,\text{Hz}$ CPU-edge).
   - `LatentCoFlowPolicy`: zero-vision-VRAM GPU AdaLN-Zero DiT-1D flow policy consuming packed CPU latent packets, coupled with lazy/async pipelined execution (`async_runtime.py`) and normalized $[-1, 1]$ dispersion-adaptive coherence sampling (`DA-CoFlow-Infer`).
   - `SmolVLACPUCompressorPatch`: context-managed, zero-retraining position-preserving SVD + `int8`/`int4` nibble-packed compression and optional CPU vision-tower offload for $450\text{M}$ SmolVLA on Full LIBERO-40.
3. **Overnight Performance Testing & Autonomous Upgrading Loop** (`src/robot_intel/overnight/`):
   - Declarative YAML campaigns (`configs/overnight/`) + bottleneck-aware adaptive proposer (`AdaptiveUpgradeProposer`), atomic JSON/JSONL persistence, exclusive lockfiles, fault isolation with dead-letter failure ledger, statistical Champion--Challenger promotion gates (10k-iter permutation test, bootstrap 95% CI, Holm--Bonferroni correction, VRAM/latency/deadline SLA checks), annotated Git champion tags, and automatic paper table sync.
4. **Unified Formal IEEE Transactions Manuscript** (`paper/main.tex`):
   - Single canonical `\documentclass[journal]{IEEEtran}` paper unifying empirical consumer-GPU baselines, `CoFlow`/`DA-CoFlow-Infer`, and `CoFlow-Zip` CPU-compressor studies with zero-drift auto-generated LaTeX tables (`paper/generated/`) and vector figures (`paper/figures/`).

---

## Quickstart (`uv` + Git + Overnight + Paper)

### 1. Environment Setup (`uv` with CUDA 12.8 or CPU Fallback)
```powershell
# Consumer NVIDIA GPU (Windows / Linux; cu128 is the default uv group):
uv sync

# CPU-only workstation fallback:
uv sync --no-group cu128 --group cpu

# Install local Git hooks (ruff pre-commit, Conventional Commits, pytest/LaTeX pre-push):
uv run python scripts/install_git_hooks.py

# Verify CUDA GPU, PyTorch, MuJoCo, LaTeX, and Git provenance:
uv run robot-intel doctor
uv run robot-intel provenance
```

### 1b. WSL Container Workflow (`wslc`)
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
> **Note on OpenVINO targets under `wslc`:** Discrete CUDA (`RTX 5070 Laptop GPU`), MuJoCo `egl` simulation rendering, and OpenVINO `CPU` run inside `wslc`; Intel `iGPU` OpenCL and `NPU` graph compilation (`GRAPH_COMPILER_DISABLED` in the WSL Level-Zero shim) require running on the native Windows host.

### 2. Run Overnight Performance Testing & Upgrading Loops
```powershell
# Fast (<2 min) smoke campaign verifying fault isolation, gating, and adaptive proposer:
uv run robot-intel overnight run --campaign configs/overnight/smoke_upgrade.yaml

# Full multi-hour overnight CPU-compressor + GPU-policy upgrading campaign:
uv run robot-intel overnight run --campaign configs/overnight/coflow_zip_upgrade.yaml --max-hours 8 --git-tag --sync-paper

# Inspect progress or render Markdown report:
uv run robot-intel overnight status --campaign-dir results/overnight/coflow_zip_overnight_v1
uv run robot-intel overnight report --campaign configs/overnight/coflow_zip_upgrade.yaml
```

### 3. Synchronize, Build, and Visually Audit the Unified LaTeX Paper
```powershell
uv run robot-intel paper sync
uv run robot-intel paper figures
uv run robot-intel paper build --check --audit-pages
```

### 4. Baseline Evaluation, Training, and Tests
```powershell
uv run robot-intel eval --config configs/pusht_diffusion.yaml --mode fast
uv run robot-intel train --config configs/pusht_diffusion.yaml --data-fraction 0.10 --steps 2000
uv run ruff check src scripts tests
uv run pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the local Git branching model, Conventional Commits specification, and experiment tagging conventions.
