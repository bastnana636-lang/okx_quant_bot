"""Nabot Quant Research & Factor Lab utilities (strictly causal verification)."""

from .factor_lab import (
    ExperimentRegistry,
    assert_causal_truncation,
    block_bootstrap_compare,
    compute_perf_metrics,
)

__all__ = [
    "ExperimentRegistry",
    "assert_causal_truncation",
    "block_bootstrap_compare",
    "compute_perf_metrics",
]
