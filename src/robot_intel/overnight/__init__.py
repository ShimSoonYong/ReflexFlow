"""Overnight performance testing, statistical regression gating, and adaptive upgrading loop."""

from robot_intel.overnight.campaign import OvernightCampaign, ProposerSpec, TrialSpec, load_campaign
from robot_intel.overnight.gates import GateDecision, PromotionGateSpec, evaluate_promotion_gate
from robot_intel.overnight.proposer import AdaptiveUpgradeProposer
from robot_intel.overnight.runner import run_overnight_campaign

__all__ = [
    "AdaptiveUpgradeProposer",
    "GateDecision",
    "OvernightCampaign",
    "PromotionGateSpec",
    "ProposerSpec",
    "TrialSpec",
    "evaluate_promotion_gate",
    "load_campaign",
    "run_overnight_campaign",
]
