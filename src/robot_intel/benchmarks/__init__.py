"""Multi-suite benchmark environments and head-to-head baseline trainers/evaluators."""

from robot_intel.benchmarks.baselines import run_baseline_suite_training
from robot_intel.benchmarks.metaworld_suite import (
    MT10_TASKS,
    evaluate_dense_metaworld_mt10,
    load_or_collect_metaworld_mt10,
)

__all__ = [
    "MT10_TASKS",
    "evaluate_dense_metaworld_mt10",
    "load_or_collect_metaworld_mt10",
    "run_baseline_suite_training",
]
