"""Modular CPU visual compressor architectures, bottlenecks, and dataset loaders."""

from reflex_flow.coflow.compressors.augmentation import (
    apply_stage_a_augmentation,
    apply_temporal_drq_augmentation,
)
from reflex_flow.coflow.compressors.blocks import (
    AttendedKeypointBottleneck,
    DWConvBlock,
    OmniSpreadKeypointBottleneck,
    PRISMKeypointBottleneck,
    RepDWBlock,
    SobelEdgeLoss,
    SpatialSoftmax2D,
    SpatialSoftmax2DWithSpread,
)
from reflex_flow.coflow.compressors.data import (
    RAMDataset,
    encode_dataset_with_cpu_compressor,
    load_image_dataset,
    load_ram_dataset,
)
from reflex_flow.coflow.compressors.deployed import (
    DeployedCPUEncoder,
    build_raw_cpu_encoder,
    is_training_free_arch,
)
from reflex_flow.coflow.compressors.learned import (
    AsymmetricCompressorModel,
    AsymmetricPixelDecoder,
    DWConvCPUEncoder,
    OmniRepDWCPUEncoder,
    PRISMRepDWCPUEncoder,
    RepDWCPUEncoder,
)
from reflex_flow.coflow.compressors.training_free import (
    TrainingFreeDCTEncoder,
    TrainingFreeFrozenR18Encoder,
    TrainingFreeHaarEncoder,
)
from reflex_flow.coflow.core.types import CompressorAugConfig, CPUCompressorConfig

__all__ = [
    "AsymmetricCompressorModel",
    "AsymmetricPixelDecoder",
    "AttendedKeypointBottleneck",
    "CPUCompressorConfig",
    "CompressorAugConfig",
    "DWConvBlock",
    "DWConvCPUEncoder",
    "DeployedCPUEncoder",
    "OmniRepDWCPUEncoder",
    "OmniSpreadKeypointBottleneck",
    "PRISMKeypointBottleneck",
    "PRISMRepDWCPUEncoder",
    "RAMDataset",
    "RepDWBlock",
    "RepDWCPUEncoder",
    "SobelEdgeLoss",
    "SpatialSoftmax2D",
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
    "load_ram_dataset",
]
