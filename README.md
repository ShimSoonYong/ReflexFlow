# robot-intel

Open-dataset visuomotor manipulation and Vision-Language-Action (VLA) research harness built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot), designed to run end-to-end on a single consumer GPU (**NVIDIA GeForce RTX 5070 Laptop, 8 GB VRAM**).

---

## Research Specification

### 1. Problem Focus & Objective
- **Domain:** Visuomotor manipulation, imitation learning, and compact Vision-Language-Action (VLA) policies.
- **Strategy:** Reproduce and benchmark open policies on standardized closed-loop manipulation simulations first, establish reliable baselines and failure-mode diagnostics, then branch into targeted novel experiments.
- **Hardware Constraint:** All datasets, training, fine-tuning, and closed-loop evaluation must run locally within **8 GB VRAM** (59 GB host RAM, local disk).

### 2. Two-Tier Benchmark Ladder

| Tier | Benchmark Suite | Purpose | Datasets (Hugging Face Hub) |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Bring-up & Fast Iteration)** | `PushT` (`gym-pusht`), `ALOHA-Sim` (`gym-aloha`) | Fast pipeline verification, single-task visuomotor dynamics, rapid ablation turnaround | `lerobot/pusht`, `lerobot/aloha_sim_insertion_human`, `lerobot/aloha_sim_transfer_cube_human` |
| **Tier 2 (Multi-Task Language-Conditioned VLA)** | `LIBERO` (`Spatial`, `Object`, `Goal`, `Long`) | Standardized language-conditioned multi-task manipulation & OOD generalization | `HuggingFaceVLA/libero` (LeRobot-formatted LIBERO demos) |

### 3. Core 3-Model Matrix (8 GB VRAM Budget)

| Policy Family | Paradigm | Role in Matrix | Training Mode (8 GB VRAM) |
| :--- | :--- | :--- | :--- |
| **Diffusion Policy** | Denoising action chunks | Classic multimodal visuomotor baseline | Train from scratch (Tier 1 & Tier 2) |
| **ACT** | Action Chunking with Transformers (CVAE) | Fast, high-precision visuomotor baseline | Train from scratch (Tier 1 & Tier 2) |
| **SmolVLA** | Compact (~450M) pretrained VLA (flow matching) | Open language-conditioned generalist VLA | Pretrained eval & bf16 fine-tuning on LIBERO |

### 4. Core Research Dimensions Measured From Day One
1. **Data Efficiency / Few-Shot Scaling:** Compare policy success rates at **10% / 25% / 100%** demonstration subsets (deterministic stratified episode subsets) to quantify when pretrained VLAs beat from-scratch policies.
2. **Compute & Real-Time Efficiency:** Track **p50 / p95 inference latency (ms)**, effective control frequency (**Hz**), and **peak GPU VRAM (MB)** on the RTX 5070 Laptop GPU.
3. **Generalization & Robustness:** Evaluate across LIBERO generalization axes (`Spatial`, `Object`, `Goal`, `Long`) and preserve rollout videos of failed episodes for qualitative failure-mode analysis.

### 5. Two-Mode Evaluation Protocol

| Mode | Tier 1 Episodes / Task | Tier 2 (LIBERO) Episodes / Task | Seeds | Logged Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **`fast`** | 10 | 10 | 1 (`seed=42`) | Metrics JSON, CSV summary row, TensorBoard scalars, failure MP4 videos |
| **`benchmark`** | 50 | 20 | 3 (`42, 100, 2026`) | Per-seed + aggregated mean/std JSON & CSV, latency p50/p95, peak VRAM, failure MP4 videos |

### 6. Experiment Tracking
- **Local-first:** Every run writes structured `metrics.json`, appends to `results/benchmark_summary.csv`, writes TensorBoard logs under `outputs/runs/<run_id>/tb`, and saves rollout MP4 videos (always saving failed episodes in `videos/failures/`).
- **Optional W&B:** Disabled by default; toggle with `--wandb` or `tracking.wandb.enabled: true` in experiment configs.

---

## Repository Layout

```text
robot_intel/
├── pyproject.toml           # Python 3.12 + LeRobot (pusht, aloha, smolvla; optional libero/wandb)
├── Dockerfile               # Reproducible NVIDIA PyTorch + headless EGL container
├── configs/                 # Declarative YAML configs for Tier 1 & Tier 2 benchmarks
│   ├── pusht_diffusion.yaml
│   ├── pusht_act.yaml
│   ├── aloha_act.yaml
│   └── libero_smolvla.yaml
├── src/robot_intel/
│   ├── cli.py               # Unified `robot-intel` CLI (doctor, eval, train, summarize)
│   ├── config.py            # Typed experiment & protocol configuration loader
│   ├── metrics.py           # Latency (p50/p95), Hz, peak VRAM tracker & episode stats
│   ├── data_subsets.py      # Deterministic 10%/25%/100% episode subset generator
│   ├── evaluator.py         # Closed-loop LeRobot sim evaluator + failure video saver
│   ├── trainer.py           # LeRobot training wrapper with subset & 8GB VRAM presets
│   └── reporting.py         # Local JSON/CSV/TensorBoard logger & markdown table renderer
├── tests/                   # Unit tests for configs, subsets, metrics, and reporting
├── outputs/                 # Gitignored checkpoints, TensorBoard logs, and rollout videos
└── results/                 # Structured benchmark summaries (CSV/Markdown)
```

---

## Quickstart

### 1. Environment Setup (Local `uv`)
```bash
uv sync --python 3.12
# Verify GPU, PyTorch CUDA, and LeRobot simulation backends:
uv run robot-intel doctor
```

For Tier 2 (`LIBERO`) support on Linux:
```bash
uv sync --python 3.12 --extra libero
```

### 2. Run a Tier-1 PushT Smoke Evaluation (`fast` mode)
```bash
uv run robot-intel eval --config configs/pusht_diffusion.yaml --mode fast
```

### 3. Train a Policy on a Data-Efficiency Subset (10% / 25% / 100%)
```bash
uv run robot-intel train --config configs/pusht_diffusion.yaml --data-fraction 0.10 --steps 2000
```

### 4. Aggregate Benchmark Results
```bash
uv run robot-intel summarize --results-dir outputs/runs
```

### 5. Docker (Reproducible GPU Container)
```bash
docker build -t robot-intel .
docker run --rm --gpus all -v "$PWD/outputs:/workspace/outputs" robot-intel doctor
```
