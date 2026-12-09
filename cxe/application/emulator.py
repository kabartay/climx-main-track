"""Analog emulator: forced statistics by pattern scaling, daily weather from training-year templates.

For a set of cells:

1. Fit, per cell and month, the mean and log standard deviation of tas/tasmax/tasmin and the log mean of pr on the
   year's predictors (forced GMST from the driver, optionally an aerosol term), over every complete training year.
2. For each target year and realization pick a template year (``cxe.domain.analog``), the same for all cells.
3. Shift the template's daily values from its own forced statistics to the target's: temperatures by mean and
   standard-deviation rescaling of the anomaly, precipitation by the ratio of forced monthly means. Monthly
   statistics become daily by periodic interpolation between mid-months.
4. Optionally (``center`` > 0) remove part of the finite template pool's mean departure from the target's forced
   statistics: per target year, variable, cell and month, the count-weighted mean monthly departure of the GMST-analog
   members (same-calendar-year members excluded, they share the test run's early state on purpose), turned into a
   daily curve with the same monthly means, scaled by ``center`` and removed from those members (subtracted for
   temperatures, divided out for rain).
5. Compute the 15 indices of each realization with an index engine and average them (plain mean).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from cxe.domain.analog import AnalogConfig, choose_templates
from cxe.domain.calendar import DAYS_PER_YEAR, MONTH_LENGTHS, MONTH_STARTS, monthly_to_daily_weights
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
        center: Fraction of the analog members' mean monthly departure from the forced statistics that is removed
            (0 = none, the S2 behaviour).
    """

    analog: AnalogConfig
    std_scaling: bool = True
    seed: int = 0
    center: float = 0.0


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

    def pool_gmst(self) -> Array:
        """Forced GMST of each template pool entry (K)."""
        return np.array([self.runs[int(r)].gmst[int(y)] for r, y in zip(self.pool_run, self.pool_year, strict=True)])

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

    def forced_daily(self, var: str, predictors: Array, n_days: int) -> Array:
        """Forced daily level of one target year: the mean (temperatures) or the mean (rain) on the linear scale.

        Args:
            var: Variable name.
            predictors: Predictor row of the target year.
            n_days: Days to produce.

        Returns:
            Array (cells, n_days) float64.
        """
        level = self._daily(self.mean[var], predictors)[:, :n_days]
        out: Array = np.exp(level) if var == "pr" else level
        return out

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
    return assemble_emulator(runs, mean, log_std)


def assemble_emulator(
    runs: list[TrainingRun], mean: dict[str, MonthlyPattern], log_std: dict[str, MonthlyPattern]
) -> FittedEmulator:
    """Join fitted (or loaded) patterns with the training runs that form the template pool.

    Args:
        runs: Training runs on the patterns' cells; every complete year of every run is a pool entry.
        mean: Variable to mean pattern (log mean for pr).
        log_std: Temperature variable to log-std pattern (empty without std scaling).

    Returns:
        The emulator.

    Raises:
        DataError: If a pattern's cell count differs from the runs'.
    """
    cells = next(iter(runs[0].fields.values())).shape[0]
    for name, pat in [*mean.items(), *log_std.items()]:
        if pat.coef.shape[1] != cells:
            raise DataError(f"assemble_emulator: pattern {name} has {pat.coef.shape[1]} cells, runs have {cells}")
    pool_run = np.concatenate([np.full(r.full_years, i) for i, r in enumerate(runs)])
    pool_year = np.concatenate([np.arange(r.full_years) for r in runs])
    return FittedEmulator(runs, mean, log_std, pool_run, pool_year)


def choose_member_templates(
    fitted: FittedEmulator, config: EmulatorConfig, target_gmst: Array, start_year: int
) -> Array:
    """Template pool entry of every target year and realization, seeded by ``config.seed``.

    The draws depend only on the pool (runs and their forced GMST) and the seed, never on the cells, so every chunk of
    cells gets the same draws and a realization is one complete set of daily fields.

    Args:
        fitted: Fitted emulator (its pool).
        config: Emulator settings (template settings and seed).
        target_gmst: Forced GMST per target year (K).
        start_year: First target calendar year.

    Returns:
        Array (years, members) of pool indices.
    """
    runs = fitted.runs
    pool_gmst = fitted.pool_gmst()
    pool_cal = np.array(
        [runs[int(r)].start_year + int(y) for r, y in zip(fitted.pool_run, fitted.pool_year, strict=True)]
    )
    pool_ssp = np.array([runs[int(r)].is_ssp for r in fitted.pool_run])
    rng = np.random.default_rng(config.seed)
    years = start_year + np.arange(target_gmst.shape[0])
    out: Array = choose_templates(target_gmst, years, pool_gmst, pool_cal, pool_ssp, config.analog, rng)
    return out


def _monthly_means(daily: Array) -> Array:
    """Monthly means of one (possibly short) year of daily values.

    Args:
        daily: Array (cells, n_days) with 0 < n_days <= 365; months without days get the last full month's value.

    Returns:
        Array (cells, 12) float64.
    """
    n_days = daily.shape[1]
    out = np.empty((daily.shape[0], 12))
    for m in range(12):
        a = int(MONTH_STARTS[m])
        b = min(n_days, a + int(MONTH_LENGTHS[m]))
        out[:, m] = daily[:, a:b].mean(axis=1, dtype=np.float64) if b > a else out[:, m - 1]
    return out


def mean_preserving_daily_weights() -> Array:
    """Weights from 12 monthly means to 365 daily values whose monthly means reproduce them exactly.

    Periodic linear interpolation between mid-month nodes smooths a month-to-month varying input; the nodes are
    solved so that each month's mean of the interpolated curve equals the given monthly mean.

    Returns:
        Array (365, 12): daily values = weights @ monthly means.
    """
    w = monthly_to_daily_weights()
    avg = np.stack([w[MONTH_STARTS[m] : MONTH_STARTS[m] + MONTH_LENGTHS[m]].mean(axis=0) for m in range(12)])
    out: Array = w @ np.linalg.inv(avg)
    return out


def analog_member_mask(fitted: FittedEmulator, templates: Array, start_year: int) -> Array:
    """Which members of each target year are GMST analogs (not same-calendar-year members of a training SSP).

    Args:
        fitted: Fitted emulator (its pool).
        templates: Array (years, members) of pool indices.
        start_year: First target calendar year.

    Returns:
        bool array (years, members).
    """
    runs = fitted.runs
    cal = np.array([runs[int(r)].start_year + int(y) for r, y in zip(fitted.pool_run, fitted.pool_year, strict=True)])
    ssp = np.array([runs[int(r)].is_ssp for r in fitted.pool_run])
    years = start_year + np.arange(templates.shape[0])
    same: Array = ssp[templates] & (cal[templates] == years[:, None])
    return ~same


def pool_departures(
    fitted: FittedEmulator, templates: Array, analog: Array, target_predictors: Array, n_days: int
) -> dict[str, Array]:
    """Count-weighted mean monthly departure of the analog members from the target's forced statistics.

    The departure of one shifted template is the monthly mean of its daily values minus the monthly mean of the
    forced daily level (temperatures), or the log of their ratio (rain).

    Args:
        fitted: Fitted emulator.
        templates: Array (years, members) of pool indices.
        analog: bool array (years, members) from ``analog_member_mask``.
        target_predictors: Array (years, n_predictors).
        n_days: Number of target days.

    Returns:
        Variable to array (years, cells, 12); zero for years without analog members.
    """
    n_years = templates.shape[0]
    cells = next(iter(fitted.runs[0].fields.values())).shape[0]
    out = {v: np.zeros((n_years, cells, 12)) for v in VARIABLES}
    for i in range(n_years):
        pool, counts = np.unique(templates[i][analog[i]], return_counts=True)
        if pool.size == 0:
            continue
        d0 = i * DAYS_PER_YEAR
        nd = min(n_days, d0 + DAYS_PER_YEAR) - d0
        weights = counts / counts.sum()
        for v in VARIABLES:
            forced = _monthly_means(fitted.forced_daily(v, target_predictors[i], nd))
            acc = np.zeros((cells, 12))
            for j, w in zip(pool, weights, strict=True):
                m = _monthly_means(fitted.target_year_fields(v, target_predictors[i], int(j), nd))
                acc += w * (np.log(np.maximum(m, 1e-12) / np.maximum(forced, 1e-12)) if v == "pr" else m - forced)
            out[v][i] = acc
    return out


def emulate_mean_indices(
    fitted: FittedEmulator,
    templates: Array,
    target_predictors: Array,
    start_year: int,
    n_days: int,
    engine: IndexEngine,
    progress: Callable[[int], None] | None = None,
    fields_sink: Callable[[int, dict[str, Array]], None] | None = None,
    center: float = 0.0,
) -> dict[str, Array]:
    """Mean over realizations of the indices of the emulated target scenario.

    Args:
        fitted: Fitted emulator.
        templates: Array (years, members) of pool indices (``choose_member_templates``).
        target_predictors: Array (years, n_predictors) of the target scenario.
        start_year: First target calendar year.
        n_days: Number of target days.
        engine: Index engine.
        progress: Called with the member number after each member.
        fields_sink: Called with the member number (from 0) and its daily fields (variable to (cells, days)) before
            its indices are computed, e.g. to save them.
        center: Fraction of the analog members' mean monthly departure that is removed (``pool_departures``).

    Returns:
        Index name to array (years, cells), the plain mean over members.

    Raises:
        DataError: If the templates do not cover the target years.
    """
    n_years, members = templates.shape
    if n_years != target_predictors.shape[0]:
        raise DataError(f"emulate_mean_indices: {n_years} template rows for {target_predictors.shape[0]} target years")
    cells = next(iter(fitted.runs[0].fields.values())).shape[0]
    analog = analog_member_mask(fitted, templates, start_year)
    shift: dict[str, Array] = {}
    if center:
        dep = pool_departures(fitted, templates, analog, target_predictors, n_days)
        weights = mean_preserving_daily_weights()
        shift = {v: (center * np.einsum("ycm,dm->ycd", d, weights)).astype(np.float32) for v, d in dep.items()}
    total: dict[str, Array] = {}
    for k in range(members):
        fields = {v: np.empty((cells, n_days), dtype=np.float32) for v in VARIABLES}
        for i in range(n_years):
            d0 = i * DAYS_PER_YEAR
            d1 = min(n_days, d0 + DAYS_PER_YEAR)
            for v in VARIABLES:
                f = fitted.target_year_fields(v, target_predictors[i], int(templates[i, k]), d1 - d0)
                if shift and analog[i, k]:
                    s_i = shift[v][i, :, : d1 - d0]
                    f = (f * np.exp(-s_i) if v == "pr" else f - s_i).astype(np.float32)
                fields[v][:, d0:d1] = f
        if fields_sink is not None:
            fields_sink(k, fields)
        idx = engine.compute(fields, start_year)
        for name, arr in idx.items():
            total[name] = total.get(name, 0.0) + arr
        if progress is not None:
            progress(k + 1)
    return {name: arr / members for name, arr in total.items()}
