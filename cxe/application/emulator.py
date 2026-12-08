"""Analog emulator: forced statistics by pattern scaling, daily weather from training-year templates.

For a set of cells:

1. Fit, per cell and month, the mean and log standard deviation of tas/tasmax/tasmin and the log mean of pr on the
   year's predictors (forced GMST from the driver, optionally an aerosol term), over every complete training year.
2. For each target year and realization pick a template year (``cxe.domain.analog``), the same for all cells.
3. Shift the template's daily values from its own forced statistics to the target's: temperatures by mean and
   standard-deviation rescaling of the anomaly, precipitation by the ratio of forced monthly means. Monthly
   statistics become daily by periodic interpolation between mid-months.
4. Compute the 15 indices of each realization with an index engine and average them (plain mean).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from cxe.domain.analog import AnalogConfig, choose_templates
from cxe.domain.calendar import DAYS_PER_YEAR, monthly_to_daily_weights
from cxe.domain.errors import DataError
from cxe.domain.pattern import MonthlyPattern, fit_monthly_pattern, monthly_stat
from cxe.domain.types import Array

TEMPERATURES = ("tas", "tasmax", "tasmin")
VARIABLES = (*TEMPERATURES, "pr")


class IndexEngine(Protocol):
    """Computes the 15 annual indices of one realization."""

    def compute(self, fields: dict[str, Array], start_year: int) -> dict[str, Array]:
        """Indices (years, cells) of daily fields (cells, days)."""
        ...


@dataclass(frozen=True)
class TrainingRun:
    """Daily fields and annual predictors of one training run on the chosen cells.

    Attributes:
        name: Run name.
        start_year: First calendar year.
        fields: Variable to array (cells, days).
        predictors: Array (years, n_predictors) with an intercept column first.
        gmst: Forced GMST per year (K), used for template choice.
        is_ssp: True for scenario runs (same-year members).
        in_fit: Whether the run's years enter the pattern fit (all runs stay in the template pool).
    """

    name: str
    start_year: int
    fields: dict[str, Array]
    predictors: Array
    gmst: Array
    is_ssp: bool
    in_fit: bool = True

    @property
    def full_years(self) -> int:
        """Number of complete 365-day years."""
        n_days = next(iter(self.fields.values())).shape[1]
        return int(min(n_days // DAYS_PER_YEAR, self.predictors.shape[0]))


@dataclass(frozen=True)
class EmulatorConfig:
    """Emulator settings.

    Attributes:
        analog: Template choice.
        std_scaling: Rescale temperature anomalies by the forced change of the monthly standard deviation.
        seed: Seed of the template choice.
    """

    analog: AnalogConfig
    std_scaling: bool = True
    seed: int = 0


@dataclass
class FittedEmulator:
    """Patterns and the template pool of a fitted emulator."""

    runs: list[TrainingRun]
    mean: dict[str, MonthlyPattern]
    log_std: dict[str, MonthlyPattern]
    pool_run: Array
    pool_year: Array
    _cache: dict[tuple[int, bytes], Array] = field(default_factory=dict, repr=False)
    _weights: Array = field(default_factory=monthly_to_daily_weights, repr=False)

    def _daily(self, pattern: MonthlyPattern, predictors: Array) -> Array:
        """Daily (cells, 365) values of a monthly pattern for one predictor row, memoised per row.

        The same template and target years recur across members, so each row is evaluated once.
        """
        key = (id(pattern), predictors.tobytes())
        cached = self._cache.get(key)
        if cached is None:
            monthly = pattern.evaluate(predictors[None, :])[:, 0, :]  # (cells, 12)
            cached = monthly @ self._weights.T  # (cells, 365)
            self._cache[key] = cached
        return cached

    def target_year_fields(self, var: str, predictors: Array, pool_index: int, n_days: int) -> Array:
        """Daily values of one variable for one target year from one template year.

        Args:
            var: Variable name.
            predictors: Predictor row of the target year.
            pool_index: Template pool entry.
            n_days: Days to produce (365, or 364 for 2100).

        Returns:
            Array (cells, n_days) float32.
        """
        run = self.runs[int(self.pool_run[pool_index])]
        year = int(self.pool_year[pool_index])
        src = run.fields[var][:, year * DAYS_PER_YEAR : year * DAYS_PER_YEAR + n_days].astype(np.float64)
        src_pred = run.predictors[year]
        mean_t = self._daily(self.mean[var], predictors)[:, :n_days]
        mean_s = self._daily(self.mean[var], src_pred)[:, :n_days]
        if var == "pr":
            out = src * np.exp(mean_t - mean_s)
        elif var in self.log_std:
            ratio = np.exp(self._daily(self.log_std[var], predictors) - self._daily(self.log_std[var], src_pred))
            out = mean_t + (src - mean_s) * ratio[:, :n_days]
        else:
            out = src + (mean_t - mean_s)
        result: Array = out.astype(np.float32)
        return result


def fit_emulator(runs: list[TrainingRun], config: EmulatorConfig) -> FittedEmulator:
    """Fit the patterns and build the template pool.

    Args:
        runs: Training runs on the chosen cells.
        config: Emulator settings.

    Returns:
        The fitted emulator.

    Raises:
        DataError: If no run has a complete year.
    """
    if not runs or all(r.full_years == 0 for r in runs):
        raise DataError("fit_emulator: no complete training year")
    fit_runs = [r for r in runs if r.in_fit]
    x = np.concatenate([r.predictors[: r.full_years] for r in fit_runs])
    mean: dict[str, MonthlyPattern] = {}
    log_std: dict[str, MonthlyPattern] = {}
    for var in VARIABLES:
        stat_kind = "logmean" if var == "pr" else "mean"
        stats = np.concatenate(
            [monthly_stat(r.fields[var][:, : r.full_years * DAYS_PER_YEAR], stat_kind) for r in fit_runs], axis=1
        )
        mean[var] = fit_monthly_pattern(stats, x)
        if var in TEMPERATURES and config.std_scaling:
            sd = np.concatenate(
                [monthly_stat(r.fields[var][:, : r.full_years * DAYS_PER_YEAR], "std") for r in fit_runs], axis=1
            )
            log_std[var] = fit_monthly_pattern(np.log(np.maximum(sd, 1e-6)), x)
    pool_run = np.concatenate([np.full(r.full_years, i) for i, r in enumerate(runs)])
    pool_year = np.concatenate([np.arange(r.full_years) for r in runs])
    return FittedEmulator(runs, mean, log_std, pool_run, pool_year)


def emulate_mean_indices(
    fitted: FittedEmulator,
    config: EmulatorConfig,
    target_predictors: Array,
    target_gmst: Array,
    start_year: int,
    n_days: int,
    engine: IndexEngine,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Array]:
    """Mean over realizations of the indices of the emulated target scenario.

    Args:
        fitted: Fitted emulator.
        config: Emulator settings.
        target_predictors: Array (years, n_predictors) of the target scenario.
        target_gmst: Forced GMST per target year.
        start_year: First target calendar year.
        n_days: Number of target days.
        engine: Index engine.
        progress: Called with the member number after each member.

    Returns:
        Index name to array (years, cells), the plain mean over members.
    """
    runs = fitted.runs
    pool_gmst = np.array([runs[int(r)].gmst[int(y)] for r, y in zip(fitted.pool_run, fitted.pool_year, strict=True)])
    pool_cal = np.array(
        [runs[int(r)].start_year + int(y) for r, y in zip(fitted.pool_run, fitted.pool_year, strict=True)]
    )
    pool_ssp = np.array([runs[int(r)].is_ssp for r in fitted.pool_run])
    n_years = target_predictors.shape[0]
    rng = np.random.default_rng(config.seed)
    templates = choose_templates(
        target_gmst, start_year + np.arange(n_years), pool_gmst, pool_cal, pool_ssp, config.analog, rng
    )
    cells = next(iter(runs[0].fields.values())).shape[0]
    total: dict[str, Array] = {}
    for k in range(config.analog.members):
        fields = {v: np.empty((cells, n_days), dtype=np.float32) for v in VARIABLES}
        for i in range(n_years):
            d0 = i * DAYS_PER_YEAR
            d1 = min(n_days, d0 + DAYS_PER_YEAR)
            for v in VARIABLES:
                fields[v][:, d0:d1] = fitted.target_year_fields(v, target_predictors[i], int(templates[i, k]), d1 - d0)
        idx = engine.compute(fields, start_year)
        for name, arr in idx.items():
            total[name] = total.get(name, 0.0) + arr
        if progress is not None:
            progress(k + 1)
    return {name: arr / config.analog.members for name, arr in total.items()}
