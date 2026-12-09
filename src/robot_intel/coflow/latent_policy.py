"""Compatibility shim re-exporting latent policy and trainer symbols."""

from robot_intel.coflow.policies import (
    FastAdaLNZeroFlowBlock,
    LatentCoFlowConfig,
    LatentCoFlowPolicy,
)
from robot_intel.coflow.trainers import (
    GPULatentSampler,
    JointCoFlowZipTrainer,
    LatentFlowTrainer,
    MeanFlowDistiller,
    ReflowDistiller,
    TrainLatentCoFlowConfig,
    train_joint_coflow_zip,
    train_latent_coflow,
    train_latent_coflow_reflow,
    train_latent_meanflow,
)

_GPULatentSampler = GPULatentSampler

__all__ = [
    "FastAdaLNZeroFlowBlock",
    "GPULatentSampler",
    "JointCoFlowZipTrainer",
    "LatentCoFlowConfig",
    "LatentCoFlowPolicy",
    "LatentFlowTrainer",
    "MeanFlowDistiller",
    "ReflowDistiller",
    "TrainLatentCoFlowConfig",
    "_GPULatentSampler",
    "train_joint_coflow_zip",
    "train_latent_coflow",
    "train_latent_coflow_reflow",
    "train_latent_meanflow",
]
