"""Compatibility shim re-exporting OpenVINO encoder and policy runtime symbols."""

from robot_intel.coflow.runtimes.openvino_common import (
    OpenVINOExportConfig,
    build_compile_config,
    collect_keypoint_ignored_scope,
    is_openvino_available,
    probe_openvino_devices,
)
from robot_intel.coflow.runtimes.openvino_encoder import (
    OpenVINOCPUEncoder,
    export_to_openvino_ir,
)
from robot_intel.coflow.runtimes.openvino_policy import (
    OpenVINOLatentPolicy,
    export_policy_to_openvino_ir,
)

_build_compile_config = build_compile_config
_collect_keypoint_ignored_scope = collect_keypoint_ignored_scope

__all__ = [
    "OpenVINOCPUEncoder",
    "OpenVINOExportConfig",
    "OpenVINOLatentPolicy",
    "_build_compile_config",
    "_collect_keypoint_ignored_scope",
    "build_compile_config",
    "collect_keypoint_ignored_scope",
    "export_policy_to_openvino_ir",
    "export_to_openvino_ir",
    "is_openvino_available",
    "probe_openvino_devices",
]
