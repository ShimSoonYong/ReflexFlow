"""Statistical Champion-Challenger regression & promotion gates for overnight loops."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class PromotionGateSpec:
    """Multi-metric statistical & SLA constraints required to promote a challenger."""

    min_sr_delta: float = 0.01  # +1.0 pp absolute SR gain for strict improvement
    min_max_reward_delta: float = 0.01
    allow_pareto_promotion: bool = True
    alpha: float = 0.05
    require_stat_sig: bool = False  # If True, requires Holm-adjusted p <= alpha for SR promotion
    max_vram_mb: float = 7500.0
    min_deadline_50hz_pct: float = 95.0
    max_p95_ms: float = 250.0
    max_packet_bytes: int | None = None
    n_permutations: int = 10_000
    n_bootstrap: int = 2_000
    seed: int = 42


@dataclass
class GateDecision:
    promoted: bool
    reason: str
    sr_delta: float
    max_reward_delta: float
    p_value_sr: float | None
    p_value_max_reward: float | None
    holm_adjusted_p_sr: float | None
    ci95_sr_delta: tuple[float, float] | None
    pareto_dominates: bool
    sla_checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.ci95_sr_delta is not None:
            d["ci95_sr_delta"] = [round(self.ci95_sr_delta[0], 5), round(self.ci95_sr_delta[1], 5)]
        return d


def permutation_test_two_sided(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_perm: int = 10_000,
    seed: int = 42,
) -> float:
    """Exact-style Monte Carlo two-sided permutation test for mean(b) - mean(a)."""
    if len(a) == 0 or len(b) == 0:
        return 1.0
    obs = abs(float(np.mean(b) - np.mean(a)))
    if obs == 0.0:
        return 1.0
    pooled = np.concatenate([a, b])
    n_a = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = abs(float(np.mean(perm[n_a:]) - np.mean(perm[:n_a])))
        if diff >= obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def bootstrap_ci_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for mean(b) - mean(a)."""
    if len(a) == 0 or len(b) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = np.mean(b[idx_b], axis=1) - np.mean(a[idx_a], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(lo), float(hi))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def _extract_episode_arrays(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    eps = record.get("episodes", [])
    if not eps:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    sr = np.array([1.0 if e.get("success") else 0.0 for e in eps], dtype=np.float64)
    mr = np.array([float(e.get("max_reward", 0.0)) for e in eps], dtype=np.float64)
    return sr, mr


def evaluate_promotion_gate(
    champion: dict[str, Any] | None,
    challenger: dict[str, Any],
    spec: PromotionGateSpec,
) -> GateDecision:
    """Decide whether `challenger` should replace `champion` under SLA & statistical gates."""
    ch_sr = float(challenger.get("success_rate", 0.0))
    ch_mr = float(challenger.get("mean_max_reward", 0.0))
    ch_vram = float(challenger.get("peak_gpu_vram_mb", 0.0))
    tel = challenger.get("telemetry", {})
    ch_p95 = float(tel.get("e2e_p95_ms", challenger.get("e2e_p95_ms", 0.0)))
    ch_dl50 = float(tel.get("deadline_50hz_pct", challenger.get("deadline_50hz_pct", 100.0)))
    ch_bytes = int(tel.get("wire_bytes_per_frame", tel.get("packet_bytes", 0)))

    finite_ok = all(np.isfinite([ch_sr, ch_mr, ch_vram, ch_p95, ch_dl50]))
    sla_checks = {
        "finite_metrics": finite_ok,
        "vram_within_budget": ch_vram <= spec.max_vram_mb,
        "deadline_50hz_ok": ch_dl50 >= spec.min_deadline_50hz_pct,
        "p95_within_budget": ch_p95 <= spec.max_p95_ms,
    }
    if spec.max_packet_bytes is not None and ch_bytes > 0:
        sla_checks["packet_bytes_ok"] = ch_bytes <= spec.max_packet_bytes

    if not all(sla_checks.values()):
        failed = [k for k, ok in sla_checks.items() if not ok]
        return GateDecision(
            promoted=False,
            reason=f"SLA gate failed: {', '.join(failed)}",
            sr_delta=0.0,
            max_reward_delta=0.0,
            p_value_sr=None,
            p_value_max_reward=None,
            holm_adjusted_p_sr=None,
            ci95_sr_delta=None,
            pareto_dominates=False,
            sla_checks=sla_checks,
        )

    if champion is None:
        return GateDecision(
            promoted=True,
            reason="Initial champion established (all SLA gates passed).",
            sr_delta=ch_sr,
            max_reward_delta=ch_mr,
            p_value_sr=None,
            p_value_max_reward=None,
            holm_adjusted_p_sr=None,
            ci95_sr_delta=None,
            pareto_dominates=True,
            sla_checks=sla_checks,
        )

    base_sr = float(champion.get("success_rate", 0.0))
    base_mr = float(champion.get("mean_max_reward", 0.0))
    base_vram = float(champion.get("peak_gpu_vram_mb", 1e9))
    base_tel = champion.get("telemetry", {})
    base_p95 = float(base_tel.get("e2e_p95_ms", champion.get("e2e_p95_ms", 1e9)))
    base_bytes = int(base_tel.get("wire_bytes_per_frame", base_tel.get("packet_bytes", 10**9)))

    sr_delta = ch_sr - base_sr
    mr_delta = ch_mr - base_mr

    a_sr, a_mr = _extract_episode_arrays(champion)
    b_sr, b_mr = _extract_episode_arrays(challenger)
    p_sr: float | None = None
    p_mr: float | None = None
    holm_p_sr: float | None = None
    ci_sr: tuple[float, float] | None = None
    if len(a_sr) > 0 and len(b_sr) > 0:
        p_sr = permutation_test_two_sided(a_sr, b_sr, n_perm=spec.n_permutations, seed=spec.seed)
        p_mr = permutation_test_two_sided(a_mr, b_mr, n_perm=spec.n_permutations, seed=spec.seed + 1)
        holm_p_sr = holm_bonferroni([p_sr, p_mr])[0]
        ci_sr = bootstrap_ci_diff(a_sr, b_sr, n_boot=spec.n_bootstrap, seed=spec.seed)

    # Check Pareto dominance on (SR higher, p95 lower, VRAM lower, wire bytes lower)
    no_worse = (
        ch_sr >= base_sr - 1e-6
        and ch_p95 <= base_p95 + 0.5
        and ch_vram <= base_vram + 5.0
        and (ch_bytes == 0 or base_bytes == 0 or ch_bytes <= base_bytes)
    )
    strictly_better_axis = (
        ch_sr > base_sr + 1e-6
        or ch_p95 < base_p95 * 0.90
        or ch_vram < base_vram * 0.90
        or (ch_bytes > 0 and base_bytes > 0 and ch_bytes < base_bytes * 0.90)
    )
    pareto_dom = bool(no_worse and strictly_better_axis)

    # Decision rule
    if sr_delta >= spec.min_sr_delta:
        if spec.require_stat_sig and holm_p_sr is not None and holm_p_sr > spec.alpha:
            return GateDecision(
                promoted=False,
                reason=f"SR improved by +{sr_delta*100:.2f}pp but Holm p={holm_p_sr:.4f} > {spec.alpha}",
                sr_delta=sr_delta,
                max_reward_delta=mr_delta,
                p_value_sr=p_sr,
                p_value_max_reward=p_mr,
                holm_adjusted_p_sr=holm_p_sr,
                ci95_sr_delta=ci_sr,
                pareto_dominates=pareto_dom,
                sla_checks=sla_checks,
            )
        return GateDecision(
            promoted=True,
            reason=f"Promoted on SR gain (+{sr_delta*100:.2f}pp, MaxR {mr_delta:+.4f}).",
            sr_delta=sr_delta,
            max_reward_delta=mr_delta,
            p_value_sr=p_sr,
            p_value_max_reward=p_mr,
            holm_adjusted_p_sr=holm_p_sr,
            ci95_sr_delta=ci_sr,
            pareto_dominates=pareto_dom,
            sla_checks=sla_checks,
        )

    if spec.allow_pareto_promotion and pareto_dom:
        return GateDecision(
            promoted=True,
            reason=(
                f"Promoted via Pareto dominance (SR {sr_delta*100:+.2f}pp, "
                f"p95 {ch_p95:.2f}ms vs {base_p95:.2f}ms, VRAM {ch_vram:.1f}MB vs {base_vram:.1f}MB)."
            ),
            sr_delta=sr_delta,
            max_reward_delta=mr_delta,
            p_value_sr=p_sr,
            p_value_max_reward=p_mr,
            holm_adjusted_p_sr=holm_p_sr,
            ci95_sr_delta=ci_sr,
            pareto_dominates=True,
            sla_checks=sla_checks,
        )

    if abs(sr_delta) < 1e-6 and mr_delta >= spec.min_max_reward_delta:
        return GateDecision(
            promoted=True,
            reason=f"Promoted on tied SR with MaxR gain ({mr_delta:+.4f}).",
            sr_delta=sr_delta,
            max_reward_delta=mr_delta,
            p_value_sr=p_sr,
            p_value_max_reward=p_mr,
            holm_adjusted_p_sr=holm_p_sr,
            ci95_sr_delta=ci_sr,
            pareto_dominates=pareto_dom,
            sla_checks=sla_checks,
        )

    return GateDecision(
        promoted=False,
        reason=f"Rejected: SR delta {sr_delta*100:+.2f}pp < +{spec.min_sr_delta*100:.2f}pp and not Pareto-dominant.",
        sr_delta=sr_delta,
        max_reward_delta=mr_delta,
        p_value_sr=p_sr,
        p_value_max_reward=p_mr,
        holm_adjusted_p_sr=holm_p_sr,
        ci95_sr_delta=ci_sr,
        pareto_dominates=False,
        sla_checks=sla_checks,
    )
