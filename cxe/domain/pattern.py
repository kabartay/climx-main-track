"""Per-cell, per-month pattern scaling of daily statistics on the global driver.

For each cell and calendar month a statistic of the daily values in that month of one year (the mean, or the log
of the standard deviation of daily anomalies, or the log of the mean for precipitation) is regressed on the year's
forced predictors (forced GMST, optionally an aerosol term). One least-squares fit per cell and month, vectorised
over cells with a shared design matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxe.domain.calendar import DAYS_PER_YEAR, MONTH_LENGTHS, MONTH_STARTS
from cxe.domain.errors import DataError
from cxe.domain.types import Array


def monthly_stat(daily: Array, stat: str) -> Array:
    """Monthly statistic of complete years of daily values.

    Args:
        daily: Array (cells, years * 365).
        stat: ``"mean"``, ``"std"`` (population) or ``"logmean"`` (log of the mean, floor 1e-12).

    Returns:
        Array (cells, years, 12) float64.

    Raises:
        DataError: If the length is not whole years or ``stat`` is unknown.
    """
    cells, n_days = daily.shape
    if n_days % DAYS_PER_YEAR:
        raise DataError(f"monthly_stat: {n_days} days is not a whole number of 365-day years")
    years = daily.reshape(cells, n_days // DAYS_PER_YEAR, DAYS_PER_YEAR)
    out = np.empty((cells, years.shape[1], 12))
    for m in range(12):
        block = years[:, :, MONTH_STARTS[m] : MONTH_STARTS[m] + MONTH_LENGTHS[m]].astype(np.float64)
        if stat == "mean":
            out[:, :, m] = block.mean(axis=2)
        elif stat == "std":
            out[:, :, m] = block.std(axis=2)
        elif stat == "logmean":
            out[:, :, m] = np.log(np.maximum(block.mean(axis=2), 1e-12))
        else:
            raise DataError(f"monthly_stat: unknown statistic {stat!r}")
    return out


@dataclass(frozen=True)
class MonthlyPattern:
    """Fitted coefficients: statistic(cell, month) = predictors @ coef[:, cell, month].

    Attributes:
        coef: Array (n_predictors, cells, 12).
    """

    coef: Array

    def evaluate(self, predictors: Array) -> Array:
        """Statistic for given predictor rows.

        Args:
            predictors: Array (n, n_predictors) shared by all cells, or (n, cells, n_predictors) per cell.

        Returns:
            Array (cells, n, 12).
        """
        if predictors.ndim == 3:
            per_cell: Array = np.einsum("ncp,pcm->cnm", predictors, self.coef)
            return per_cell
        out: Array = np.einsum("np,pcm->cnm", predictors, self.coef)
        return out


def fit_monthly_pattern(stat: Array, predictors: Array, ridge: float = 0.0) -> MonthlyPattern:
    """Least squares per cell and month with a shared design matrix.

    Args:
        stat: Array (cells, n_obs, 12) of monthly statistics, one row per training year.
        predictors: Array (n_obs, n_predictors), including an intercept column.
        ridge: Ridge penalty on non-intercept coefficients (0 = ordinary least squares).

    Returns:
        The fitted pattern.

    Raises:
        DataError: If the row counts differ.
    """
    _, n_obs, _ = stat.shape
    if predictors.ndim == 3:
        return _fit_cellwise(stat, predictors, ridge)
    if predictors.shape[0] != n_obs:
        raise DataError(f"fit_monthly_pattern: {n_obs} statistic rows but {predictors.shape[0]} predictor rows")
    gram = predictors.T @ predictors
    penalty = np.eye(gram.shape[0]) * ridge
    penalty[0, 0] = 0.0
    solve = np.linalg.solve(gram + penalty, predictors.T)  # (p, n_obs)
    coef = np.einsum("pn,cnm->pcm", solve, stat)
    return MonthlyPattern(coef)


def _fit_cellwise(stat: Array, predictors: Array, ridge: float) -> MonthlyPattern:
    """Least squares per cell and month when every cell has its own design matrix.

    Args:
        stat: Array (cells, n_obs, 12).
        predictors: Array (n_obs, cells, n_predictors), intercept first.
        ridge: Ridge penalty on non-intercept coefficients.

    Returns:
        The fitted pattern.

    Raises:
        DataError: If the row counts differ.
    """
    if predictors.shape[0] != stat.shape[1] or predictors.shape[1] != stat.shape[0]:
        raise DataError(f"fit_monthly_pattern: stat {stat.shape} vs per-cell predictors {predictors.shape}")
    gram = np.einsum("ncp,ncq->cpq", predictors, predictors)
    penalty = np.eye(gram.shape[1]) * ridge
    penalty[0, 0] = 0.0
    rhs = np.einsum("ncp,cnm->cpm", predictors, stat)
    coef = np.linalg.solve(gram + penalty[None], rhs)  # (cells, p, 12)
    return MonthlyPattern(np.transpose(coef, (1, 0, 2)))
