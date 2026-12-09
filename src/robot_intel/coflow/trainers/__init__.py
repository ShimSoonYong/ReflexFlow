"""Modular training pipelines for CoFlow-Zip compressors, latent policies, and distillers."""

from robot_intel.coflow.trainers.compressor import (
    CompressorTrainer,
    TrainCompressorConfig,
    build_or_train_cpu_compressor,
    train_policy_guided_cpu_compressor,
)
from robot_intel.coflow.trainers.distillation import (
    MeanFlowDistiller,
    ReflowDistiller,
    train_latent_coflow_reflow,
    train_latent_meanflow,
)
from robot_intel.coflow.trainers.joint import JointCoFlowZipTrainer, train_joint_coflow_zip
from robot_intel.coflow.trainers.latent_flow import (
    GPULatentSampler,
    LatentFlowTrainer,
    TrainLatentCoFlowConfig,
    train_latent_coflow,
)

__all__ = [
    "CompressorTrainer",
    "GPULatentSampler",
    "JointCoFlowZipTrainer",
    "LatentFlowTrainer",
    "MeanFlowDistiller",
    "ReflowDistiller",
    "TrainCompressorConfig",
    "TrainLatentCoFlowConfig",
    "build_or_train_cpu_compressor",
    "train_joint_coflow_zip",
    "train_latent_coflow",
    "train_latent_coflow_reflow",
    "train_latent_meanflow",
    "train_policy_guided_cpu_compressor",
]
