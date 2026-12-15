"""Automated experiment campaign management, statistical gating, and adaptive search."""

from reflex_flow.campaigns.gates import (
    GateDecision,
    PromotionGateSpec,
    bootstrap_ci_diff,
    evaluate_promotion_gate,
    holm_bonferroni,
    permutation_test_two_sided,
)
from reflex_flow.campaigns.proposer import AdaptiveUpgradeProposer
from reflex_flow.campaigns.runner import render_campaign_summary, run_campaign
from reflex_flow.campaigns.spec import ExperimentCampaign, ProposerSpec, TrialSpec, load_campaign

__all__ = [
    "AdaptiveUpgradeProposer",
    "ExperimentCampaign",
    "GateDecision",
    "PromotionGateSpec",
    "ProposerSpec",
    "TrialSpec",
    "bootstrap_ci_diff",
    "evaluate_promotion_gate",
    "holm_bonferroni",
    "load_campaign",
    "permutation_test_two_sided",
    "render_campaign_summary",
    "run_campaign",
]
