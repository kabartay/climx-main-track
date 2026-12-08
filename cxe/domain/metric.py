"""Region-wise nNSE, the main-track metric, on any set of cells.

Same arithmetic as the hosts' ``rnNSE.py`` (population variance over time, validity threshold 1e-6,
nNSE = R2 / (2 - R2), cos-latitude weighted mean per AR6 region, equal mean over regions, then over indices),
restricted to the cells given. On all land cells of the 192 x 288 grid it equals the official score.
"""

from __future__ import annotations

import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array

VAR_EPS_SQ = 1e-6


def nnse_cells(truth: Array, pred: Array) -> Array:
    """Cell-level nNSE of one index.

    Args:
        truth: Array (years, cells).
        pred: Array (years, cells).

    Returns:
        Array (cells,) with NaN where the cell is invalid (variance <= 1e-6).

    Raises:
        DataError: If shapes differ or a prediction is not finite.
    """
    if truth.shape != pred.shape:
        raise DataError(f"nnse_cells: truth {truth.shape} vs prediction {pred.shape}")
    if not np.isfinite(pred).all():
        raise DataError("nnse_cells: prediction has NaN or infinite values")
    t = truth.astype(np.float64)
    var = t.var(axis=0)
    mse = ((t - pred.astype(np.float64)) ** 2).mean(axis=0)
    valid = var > VAR_EPS_SQ
    r2 = 1.0 - mse / np.maximum(var, VAR_EPS_SQ)
    out: Array = np.where(valid, r2 / (2.0 - r2), np.nan)
    return out


def region_score(nnse: Array, regions: Array, lat_deg: Array) -> float:
    """Equal-weight mean over regions of the cos-latitude weighted regional mean nNSE.

    Args:
        nnse: Cell-level nNSE (cells,), NaN for invalid cells.
        regions: AR6 region code per cell (cells,).
        lat_deg: Latitude in degrees per cell (cells,).

    Returns:
        The index score (NaN if no region has a valid cell).
    """
    w = np.cos(np.deg2rad(lat_deg))
    scores = []
    for code in np.unique(regions):
        sel = (regions == code) & np.isfinite(nnse)
        if w[sel].sum() < 1e-12:
            continue
        scores.append(float(np.sum(nnse[sel] * w[sel]) / np.sum(w[sel])))
    return float(np.mean(scores)) if scores else float("nan")


def score_indices(truth: dict[str, Array], pred: dict[str, Array], regions: Array, lat_deg: Array) -> dict[str, float]:
    """Per-index scores and their mean (key ``"score"``).

    Args:
        truth: Index name to array (years, cells).
        pred: Index name to array (years, cells), same keys.
        regions: AR6 region code per cell.
        lat_deg: Latitude per cell in degrees.

    Returns:
        Score per index and the overall mean under ``"score"``.
    """
    out = {name: region_score(nnse_cells(truth[name], pred[name]), regions, lat_deg) for name in truth}
    out["score"] = float(np.nanmean(list(out.values())))
    return out
