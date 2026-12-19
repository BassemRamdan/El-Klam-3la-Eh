"""Unified M5 evaluation, metrics, confusion matrices, ablations, and error analysis."""

from .metrics import (
    compute_classification_summary,
    compute_dialect_breakdown,
    compute_script_breakdown,
    compute_switch_point_breakdown,
)

__all__ = [
    "compute_classification_summary",
    "compute_switch_point_breakdown",
    "compute_script_breakdown",
    "compute_dialect_breakdown",
]
