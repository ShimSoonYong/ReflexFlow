"""Modular CPU visual compressor architectures, bottlenecks, and dataset loaders."""

from robot_intel.coflow.compressors.augmentation import (
    apply_stage_a_augmentation,
    apply_temporal_drq_augmentation,
)
from robot_intel.coflow.compressors.blocks import (
    AttendedKeypointBottleneck,
    DWConvBlock,
    OmniSpreadKeypointBottleneck,
    PRISMKeypointBottleneck,
    RepDWBlock,
    SobelEdgeLoss,
    SpatialSoftmax2DWithSpread,
)
from robot_intel.coflow.compressors.data import (
    encode_dataset_with_cpu_compressor,
    load_image_dataset,
)
from robot_intel.coflow.compressors.dense_repvit import (
    DenseRepViTCPUEncoder,
    DenseSpatialKeypointBottleneck,
    ste_quantize_hybrid_wire,
)
from robot_intel.coflow.compressors.deployed import (
    DeployedCPUEncoder,
    build_raw_cpu_encoder,
    is_training_free_arch,
)
from robot_intel.coflow.compressors.learned import (
    AsymmetricCompressorModel,
    AsymmetricPixelDecoder,
    DWConvCPUEncoder,
    OmniRepDWCPUEncoder,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
)
from robot_intel.coflow.compressors.training_free import (
    TrainingFreeDCTEncoder,
    TrainingFreeFrozenR18Encoder,
    TrainingFreeHaarEncoder,
)
from robot_intel.coflow.core.types import CompressorAugConfig, CPUCompressorConfig

__all__ = [
    "AsymmetricCompressorModel",
    "AsymmetricPixelDecoder",
    "AttendedKeypointBottleneck",
    "CPUCompressorConfig",
    "CompressorAugConfig",
    "DWConvBlock",
    "DWConvCPUEncoder",
    "DenseRepViTCPUEncoder",
    "DenseSpatialKeypointBottleneck",
    "DeployedCPUEncoder",
    "OmniRepDWCPUEncoder",
    "OmniSpreadKeypointBottleneck",
    "PRISMKeypointBottleneck",
    "PRISMRepDWCPUEncoder",
    "RepDWBlock",
    "RepDWCPUEncoder",
    "SobelEdgeLoss",
    "SpatialSoftmax2DWithSpread",
    "TrainingFreeDCTEncoder",
    "TrainingFreeFrozenR18Encoder",
    "TrainingFreeHaarEncoder",
    "apply_stage_a_augmentation",
    "apply_temporal_drq_augmentation",
    "build_raw_cpu_encoder",
    "encode_dataset_with_cpu_compressor",
    "is_training_free_arch",
    "load_image_dataset",
    "ste_quantize_hybrid_wire",
]
