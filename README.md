# ReflexFlow

[![CI](https://github.com/ShimSoonYong/ReflexFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/ShimSoonYong/ReflexFlow/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![OpenVINO Toolkit](https://img.shields.io/badge/OpenVINO%20Toolkit-Intel%20CPU%202026.5-0068B5?logo=intel&logoColor=white)](https://docs.openvino.ai/)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.7-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Built with Antigravity CLI](https://img.shields.io/badge/Built%20with-Antigravity%20CLI-4285F4?logo=google&logoColor=white)](https://antigravity.google)

**Off-GPU Reactive Residual Control for Asynchronous Vision-Language-Action Models.**

`ReflexFlow` is a modular, `4.23M`-parameter CPU-resident reactive residual layer executed via the **OpenVINO toolkit on Intel CPU** (two pinned host CPU threads, FP32 IR, no NPU/iGPU drivers required) alongside frozen GPU Vision-Language-Action (VLA) models (`450M SmolVLA`) at `246.7 Hz` (`4.05 ms`, `100%` `<=10 ms` compliance inside containerized Linux; `350.3 Hz` / `2.85 ms` on native host) with `+0.0 MB` discrete GPU VRAM overhead—leaving remaining multi-core CPU headroom free for ROS 2 middleware and low-level control. While static zero-delay (`d=0`) accuracy tracks the frozen System-2 backbone (`75.8%` vs. GPU `A2C2` `82.5%`, `p=0.261`), `ReflexFlow` decisively outperforms GPU baselines under realistic asynchronous and accidental disturbances (lag, live GPU contention, and mid-episode `4 cm` physical object shifts), composes without retraining on top of existing asynchronous VLA schedulers (`RTC`, `DA-CoFlow`), supports lightweight per-backbone CPU adapter fine-tuning (`1,500` steps, ~3 min), and runs standalone on CPU-only embedded platforms (`PushT` HIL, `0.0 MB` dGPU). Built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot) and reproducible inside a `wslc` GPU/EGL container.

---

## Key Empirical Results (`4,800` Closed-Loop Episodes)

| Benchmark / Metric | SmolVLA Naive | SmolVLA + RTC | SmolVLA + VLASH | SmolVLA + A2C2 (GPU) | **SmolVLA + ReflexFlow (CPU OV)** |
|---|---:|---:|---:|---:|---:|
| **LIBERO-40 Macro SR** ($N{=}120$/arm) | 79.2% | -- | -- | 82.5% | **75.8%** (vs. `1.7%` Alone, $p_{\text{Holm}}{=}0.0052$) |
| **LIBERO-Spatial Lag ($d{=}8$ / $d{=}16$)** | 3.3% / 0.0% | 73.3% / 56.7% | 20.0% / 6.7% | 70.0% / 56.7% | **70.0% / 66.7%** ($p_{\text{Holm}}{=}0.0052$ vs. Naive) |
| **Real Two-Thread Async (Spatial / LIBERO-10)** | 73.3% / 70.0% | -- | -- | 83.3% / 60.0% | **83.3% / 80.0%** (**81.7%** macro) |
| **LIBERO-Dynamic (`4 cm` Shift + HIL, Macro)** | 1.7% | 20.0% | 20.0% | 33.3% | **36.7%** (`RTC+RF`: **31.7%**, `DA+RF`: **38.3%** `#1`) |
| **System-1 Rate / 100 Hz Compliance** | 2.8 Hz / 0.0% | 1.3 Hz / 0.0% | 1.6 Hz / 0.0% | 80.6 Hz / 42.5% | **246.7 Hz / 100.0%** (`4.05 ms`) |
| **Added dGPU VRAM ($\Delta$ vs. SmolVLA)** | `+0.0 MB` | `+459.2 MB` | `+0.0 MB` | `+58.0 MB` (`+74.4 MB` async) | **`+0.0 MB`** (`-200.1 MB` w/ SVD+INT8) |

---

## Architecture Highlights

1. **Off-GPU Stereo Visual Compression (`OmniRepDW`)** (`src/reflex_flow/coflow/compressors/`):
   - Structurally reparameterized depthwise encoder ($169\text{K}$ fused parameters) extracting Spread-Aware `SpatialSoftmax2D` keypoints, spatial attention features, and global scene summaries strictly via the OpenVINO toolkit on Intel CPU (`+0.0 MB` dGPU VRAM).
2. **$1$-NFE Staleness-Gated Anchored Residual Rectified Flow (`ReflexFlow`)** (`src/reflex_flow/system1/`):
   - Compact $4.06\text{M}$ AdaLN-Zero DiT-1D jointly fine-tuned end-to-end with `OmniRepDW`, conditioned on compressed stereo history, temporal motion descriptors, time-aligned System-2 reference slice $\tilde{\mathbf{a}}^{\mathrm{S2}}_t$, and staleness age $\tilde{d}_t$ with a dedicated unconditional head for `ReflexFlow-Alone` ablation.
   - Compiled to static FP32 IR via the OpenVINO toolkit (`compress_to_fp16=False`, 2 Intel CPU threads) achieving `4.05 ms` (`246.7 Hz`, `100%` $\le 10\,\text{ms}$ compliance) in containerized Linux and `2.85 ms` (`350.3 Hz`) on native Windows host.
3. **Training-Free System-2 ViT Visual Feature Compression & Coherence** (`src/reflex_flow/coflow/vla_cpu_compress.py`, `inference.py`):
   - Position-preserving truncated SVD + `int8` transport compresses SmolVLA's `64` SigLIP ViT patch embeddings per camera by `47.5x–94.3x` and reduces dGPU peak VRAM by `200.1 MB` (`921.9 -> 721.8 MB`) while preserving VLM RoPE positions; `DA-CoFlow-Infer` provides scale-invariant candidate chunk selection.
4. **Synchronized Collaborative Dual-System Benchmarks** (`src/reflex_flow/benchmarks/`):
   - Unified 3-seed evaluation across **Full LIBERO-40**, **Asynchronous Observation Delays ($d \in \{0,4,8,12,16\}$)**, **Two-Thread Real-Time GPU/CPU Async Execution**, **`LIBERO-Dynamic` Mid-Episode Physical Object Displacements (`4 cm` at `t=20`)**, **GPU `A2C2` Residual Co-Tenancy**, **`ReflexFlow-Alone` Grounding Ablation**, and **5-Profile PushT HIL Stress**.

---

## Quickstart (`uv` + `wslc` + OpenVINO + LaTeX)

### 1. Host Environment Setup
```powershell
uv sync
uv run python scripts/setup_env.py --install-hooks
uv run reflex-flow doctor
uv run reflex-flow provenance
```

### 2. WSL GPU/EGL Container Workflow (`wslc`)
`LIBERO` MuJoCo EGL rendering and System-2 + System-1 collaborative evaluations run reproducibly in `reflex-flow:latest` ([Containerfile](Containerfile)):
```powershell
.\scripts\wslc.ps1 build
.\scripts\wslc.ps1 doctor
.\scripts\wslc.ps1 test
uv run python scripts/setup_env.py --prefetch --include-libero
```

### 3. Training, Collaborative Evaluation, Stats & Paper Sync
```powershell
# Train 3-seed System-1 ReflexFlow + GPU A2C2 comparator inside wslc:
.\scripts\wslc.ps1 run --entrypoint python reflex-flow:latest scripts/train.py --suite libero

# Evaluate Dual-System collaborative arms (delay sweep, dynamic perturbations, LIBERO-40):
uv run python scripts/evaluate.py --mode libero --suite libero_spatial --method smolvla_reflexflow --obs-delay 8 --ckpt-root outputs/reflexflow/libero

# Compute 10k-permutation Holm-Bonferroni stats and rebuild IEEEtran LaTeX PDF + arXiv tarball:
uv run python scripts/analyze.py --suite all
uv run python scripts/paper.py --all --arxiv
```

---

## Citation & License
Licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). See [CITATION.cff](CITATION.cff) for BibTeX metadata.
