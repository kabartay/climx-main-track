"""Indices layer: a fast re-implementation of the 15 official ClimX indices (numpy and numba only)."""

from cxe.indices.fast import (
    DAYS_PER_YEAR,
    INDEX_NAMES,
    IndicesError,
    Thresholds,
    compute_indices,
    compute_thresholds,
)

__all__ = [
    "DAYS_PER_YEAR",
    "INDEX_NAMES",
    "IndicesError",
    "Thresholds",
    "compute_indices",
    "compute_thresholds",
]
