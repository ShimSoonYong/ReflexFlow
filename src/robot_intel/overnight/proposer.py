"""Adaptive bottleneck-aware hypothesis/hyperparameter proposer for overnight upgrading loops."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np

from robot_intel.overnight.campaign import ProposerSpec, TrialSpec


def _param_fingerprint(params: dict[str, Any]) -> str:
    raw = json.dumps(params, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


class AdaptiveUpgradeProposer:
    """Proposes bounded next-iteration challenger trials using ledger diagnostics + seeded UCB.

    Diagnostic rules prioritize targeted upgrades before exploring the bounded search space:
      1. High chunk-boundary overlap (`mean_overlap_rms > 0.065`) -> increase DA candidates / tune gate.
      2. High tail latency (`e2e_p95_ms > 20.0` or `deadline_50hz_pct < 98%`) -> lower NFE / switch `int8` wire.
      3. Low HIL noise robustness -> raise Stage-A photometric jitter & sensor noise augmentation.
      4. Residual exploration -> deterministic UCB-like scoring over untested search-space combinations.
    """

    def __init__(self, spec: ProposerSpec) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        self._seen_fingerprints: set[str] = set()

    def register_existing(self, ledger_records: list[dict[str, Any]]) -> None:
        for rec in ledger_records:
            params = rec.get("params")
            if isinstance(params, dict):
                self._seen_fingerprints.add(_param_fingerprint(params))

    def _diagnose_bottleneck(self, champion: dict[str, Any] | None) -> list[str]:
        if champion is None:
            return ["explore"]
        tags: list[str] = []
        tel = champion.get("telemetry", {})
        p95 = float(tel.get("e2e_p95_ms", 0.0))
        dl50 = float(tel.get("deadline_50hz_pct", 100.0))
        ov = float(tel.get("mean_overlap_rms", tel.get("mean_overlap_mse", 0.0)))
        sr = float(champion.get("success_rate", 0.0))
        if p95 > 20.0 or dl50 < 98.0:
            tags.append("latency")
        if ov > 0.065:
            tags.append("coherence")
        if sr < 0.50:
            tags.append("accuracy")
        return tags or ["explore"]

    def propose_next(
        self,
        round_idx: int,
        champion: dict[str, Any] | None,
        ledger_records: list[dict[str, Any]],
    ) -> TrialSpec | None:
        """Return the next bounded TrialSpec, or None if search space is exhausted."""
        self.register_existing(ledger_records)
        space = self.spec.search_space
        if not space:
            return None

        bottlenecks = self._diagnose_bottleneck(champion)
        base = copy.deepcopy(self.spec.base_params)
        if champion and isinstance(champion.get("params"), dict):
            # Warm-start from current champion's parameters when present
            for k, v in champion["params"].items():
                if k in space or k in base:
                    base[k] = v

        # Generate candidate mutations prioritized by diagnosed bottleneck
        candidates: list[tuple[str, dict[str, Any]]] = []

        if "latency" in bottlenecks:
            for key, prefer in [
                ("num_steps", [1, 2]),
                ("latent_dtype", ["int8", "fp16"]),
                ("cpu_threads", [4, 6, 8]),
            ]:
                for val in prefer:
                    if key in space and val in space[key]:
                        p = dict(base)
                        p[key] = val
                        candidates.append((f"latency:{key}={val}", p))

        if "coherence" in bottlenecks:
            for key, prefer in [
                ("num_candidates", [8, 16, 4]),
                ("disp_gate_center", [0.015, 0.025, 0.04]),
            ]:
                for val in prefer:
                    if key in space and val in space[key]:
                        p = dict(base)
                        p[key] = val
                        candidates.append((f"coherence:{key}={val}", p))

        if "accuracy" in bottlenecks:
            for key, prefer in [
                ("aug_noise_std", [0.03, 0.04, 0.02]),
                ("joint_steps", [12000, 16000, 8000]),
                ("num_candidates", [8, 16]),
                ("num_steps", [4, 2]),
            ]:
                for val in prefer:
                    if key in space and val in space[key]:
                        p = dict(base)
                        p[key] = val
                        candidates.append((f"accuracy:{key}={val}", p))

        # Single-coordinate sweeps and randomized bounded combinations for full coverage
        keys = sorted(space.keys())
        for k in keys:
            for val in space[k]:
                p = dict(base)
                p[k] = val
                candidates.append((f"sweep:{k}={val}", p))

        for _ in range(32):
            p = dict(base)
            for k in keys:
                vals = space[k]
                p[k] = vals[int(self.rng.integers(0, len(vals)))]
            candidates.append(("explore:random_bounded", p))

        for reason, params in candidates:
            fp = _param_fingerprint(params)
            if fp not in self._seen_fingerprints:
                self._seen_fingerprints.add(fp)
                return TrialSpec(
                    trial_id=f"auto_r{round_idx:02d}_{fp[:6]}",
                    executor=self.spec.executor,
                    benchmark=self.spec.benchmark,
                    description=f"Adaptive proposer ({', '.join(bottlenecks)}) -> {reason}",
                    params=params,
                    origin="adaptive_proposer",
                )
        return None
