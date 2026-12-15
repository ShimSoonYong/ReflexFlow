"""Declarative YAML campaign specifications for automated benchmark sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reflex_flow.campaigns.gates import PromotionGateSpec


@dataclass
class TrialSpec:
    trial_id: str
    executor: str  # "synthetic_smoke" | "cpu_zip_eval" | "cpu_zip_joint_upgrade" | "dense_train_eval"
    benchmark: str = "pusht_cpu_zip"
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    timeout_minutes: float = 90.0
    origin: str = "declarative"


@dataclass
class ProposerSpec:
    enabled: bool = False
    max_rounds: int = 0
    seed: int = 42
    benchmark: str = "pusht_cpu_zip"
    executor: str = "cpu_zip_eval"
    base_params: dict[str, Any] = field(default_factory=dict)
    search_space: dict[str, list[Any]] = field(default_factory=dict)


@dataclass
class ExperimentCampaign:
    campaign_id: str
    description: str = ""
    output_root: str = "results/campaigns"
    champions_root: str = "results/champions"
    max_hours: float = 8.0
    gate: PromotionGateSpec = field(default_factory=PromotionGateSpec)
    proposer: ProposerSpec = field(default_factory=ProposerSpec)
    trials: list[TrialSpec] = field(default_factory=list)


def load_campaign(path: str | Path) -> ExperimentCampaign:
    """Load an ExperimentCampaign specification from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    gate_raw = raw.get("gate", {})
    gate = PromotionGateSpec(**gate_raw) if isinstance(gate_raw, dict) else PromotionGateSpec()

    prop_raw = raw.get("proposer", {})
    proposer = ProposerSpec(**prop_raw) if isinstance(prop_raw, dict) else ProposerSpec()

    trials = [TrialSpec(**t) for t in raw.get("trials", [])]
    return ExperimentCampaign(
        campaign_id=str(raw["campaign_id"]),
        description=str(raw.get("description", "")),
        output_root=str(raw.get("output_root", "results/campaigns")),
        champions_root=str(raw.get("champions_root", "results/champions")),
        max_hours=float(raw.get("max_hours", 8.0)),
        gate=gate,
        proposer=proposer,
        trials=trials,
    )
