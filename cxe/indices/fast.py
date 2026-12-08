"""Fast numba re-implementation of the 15 official ClimX indices, matching the host's xclim code.

The official scorer (``refs/ClimX/src/indices_xclim.py`` plus ``format_indices``) is the reference. This module
reproduces its numbers on arrays of shape ``(cells, days)`` so that many emulator realizations can be scored at
native resolution without xarray. Every comparison below copies an operator, a dtype or a loop order of the official
path; the reasons are listed here because several are not obvious.

Calendar and years:
    Inputs are 365-day (noleap) series starting on 1 January of ``start_year``. Year ``y`` is the slice
    ``[365 * y, 365 * (y + 1))``; a last partial year (the SSP series end on 30 December) is kept with fewer days.

Dtypes (they decide boundary cases):
    * Temperatures stay float32. xarray compares float32 data with a Python float threshold in float32, so
      ``tasmin < 273.15`` is evaluated as ``tasmin < float32(273.15)``.
    * Precipitation is ``pr[kg m-2 s-1] * 86400`` evaluated in float32, giving float32 mm/day.
    * Percentile thresholds (xclim ``percentile_doy``, method 8, window 5) come out float64 and are compared with
      the float32 data promoted to float64. The R95p threshold is the float64 percentile times 86400.
    * R95p and SDII sum float32 values sequentially in float32 in time order, as xarray's nansum does along axis 0.
      SDII divides the float32 sum by the integer count in float64.

Operators:
    FD ``tasmin < 273.15``, SU ``tasmax > 298.15``, ID ``tasmax < 273.15``, TR ``tasmin > 293.15`` (all K),
    CDD ``pr < 1`` and CWD ``pr > 1`` (strict, so a day of exactly 1 mm/day breaks both runs), R10mm ``pr >= 10``,
    SDII wet day ``pr >= 1``, R95p ``pr > percentile`` (no wet-day condition on the percentile sample),
    WSDI ``tasmax > p90`` and CSDI ``tasmin < p10``, both counting the days of runs of at least 6 days inside each
    calendar year (runs do not cross 31 December).

Rx5day:
    The 5-day sum is xarray's rolling sum over the whole series (windows may start in the previous year; the first
    four days of the series have no value). xarray hands it to bottleneck's ``move_sum``, which for float32 keeps a
    float32 running sum updated as ``asum += new - old``. The rounding error therefore accumulates along the series
    (up to about 3e-4 mm after 31,000 days) and this module reproduces it exactly instead of summing each window
    afresh. The yearly value is the maximum over days (monthly maximum followed by yearly maximum in the official
    code is the same number).

GSL:
    xclim ``season`` on ``tas >= 5 degC`` per calendar year: start is the first day of a run of 6 warm days that
    starts before 1 July (index 181), end is the first day at or after 1 July that begins a run of 6 days below
    the threshold, and the length is ``end - start`` (``size - start`` when no end exists, which is why a last year
    with 364 days differs from a full one; 0 when no start exists).

Inputs must be finite. There is no NaN handling because the competition fields have none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import get_num_threads, njit, prange

from cxe.domain.errors import CxeError
from cxe.domain.types import Array

DAYS_PER_YEAR = 365
INDEX_NAMES: tuple[str, ...] = (
    "FD",
    "SU",
    "ID",
    "TR",
    "GSL",
    "TXx",
    "TNn",
    "WSDI",
    "CSDI",
    "Rx5day",
    "CDD",
    "CWD",
    "R95p",
    "SDII",
    "R10mm",
)
BASE_PERIOD_YEARS = (1961, 1990)
PERCENTILE_WINDOW = 5
KG_M2_S_TO_MM_DAY = 86400
SPELL_MIN_DAYS = 6
GSL_MID_INDEX = 181  # 0-based day of year of 1 July in a noleap calendar
GSL_WINDOW = 6
_HALF_WINDOW = PERCENTILE_WINDOW // 2
_ALPHA = 1.0 / 3.0
_BETA = 1.0 / 3.0

_THR_273_15 = np.float32(273.15)
_THR_298_15 = np.float32(298.15)
_THR_293_15 = np.float32(293.15)
_THR_278_15 = np.float32(278.15)  # 5 degC in K


class IndicesError(CxeError):
    """Index inputs are malformed (shape, dtype, calendar coverage) or contain non-finite values."""


@dataclass(frozen=True)
class Thresholds:
    """Day-of-year thresholds taken from the 1961-1990 historical base period.

    Attributes:
        tasmax_p90: 90th percentile of tasmax in K, shape ``(365, cells)``, float64.
        tasmin_p10: 10th percentile of tasmin in K, shape ``(365, cells)``, float64.
        pr_p95_mm_day: 95th percentile of pr in mm/day (percentile of kg m-2 s-1 times 86400), shape
            ``(365, cells)``, float64.
    """

    tasmax_p90: Array
    tasmin_p10: Array
    pr_p95_mm_day: Array


def _quantile_tables(quantile: float, max_n: int) -> tuple[Array, Array, Array]:
    """Build xclim's method-8 interpolation tables for every sample size up to ``max_n``.

    The arithmetic mirrors ``xclim.core.utils._nan_quantile`` (float64, same operation order).

    Args:
        quantile: Quantile in [0, 1], computed by the caller as ``percent / 100.0``.
        max_n: Largest number of valid samples.

    Returns:
        ``(prev, nxt, gamma)`` indexed by sample size ``n``: positions in the sorted valid samples and the
        interpolation weight. Positions at or beyond ``n - 1`` select the maximum, below 0 the minimum.
    """
    n = np.arange(max_n + 1, dtype=np.float64)
    virtual = n * quantile + (_ALPHA + quantile * (1 - _ALPHA - _BETA)) - 1
    prev = np.floor(virtual)
    nxt = prev + 1
    above = virtual >= n - 1
    prev[above] = n[above] - 1
    nxt[above] = n[above] - 1
    below = virtual < 0
    prev[below] = 0
    nxt[below] = 0
    gamma = virtual - prev
    return (
        np.maximum(prev, 0).astype(np.int64),
        np.maximum(nxt, 0).astype(np.int64),
        gamma,
    )


@njit(parallel=True, cache=True)
def _percentile_doy_kernel(
    data: Array,
    n_base_years: int,
    prev_tab: Array,
    next_tab: Array,
    gamma_tab: Array,
    scale: float,
    out: Array,
) -> None:
    """Fill ``out[doy, cell]`` with the windowed day-of-year percentile of one base-period variable."""
    n_cells = data.shape[0]
    n_days = n_base_years * DAYS_PER_YEAR
    width = n_base_years * PERCENTILE_WINDOW
    for c in prange(n_cells):
        buf = np.empty(width, dtype=np.float32)
        for doy in range(DAYS_PER_YEAR):
            n = 0
            for yr in range(n_base_years):
                centre = yr * DAYS_PER_YEAR + doy
                for off in range(-_HALF_WINDOW, _HALF_WINDOW + 1):
                    idx = centre + off
                    if 0 <= idx < n_days:
                        buf[n] = data[c, idx]
                        n += 1
            srt = np.sort(buf[:n])
            left = np.float64(srt[prev_tab[n]])
            right = np.float64(srt[next_tab[n]])
            g = gamma_tab[n]
            diff = np.float64(np.float32(srt[next_tab[n]] - srt[prev_tab[n]]))
            val = right - diff * (1 - g) if g >= 0.5 else left + diff * g
            out[doy, c] = val * scale


def _check_2d_float32(name: str, arr: Array) -> Array:
    """Return ``arr`` as C-contiguous float32 after checking it is 2-D float32."""
    if arr.ndim != 2:
        raise IndicesError(f"{name}: expected shape (cells, days), got {arr.shape}")
    if arr.dtype != np.float32:
        raise IndicesError(f"{name}: expected float32, got {arr.dtype}")
    return np.ascontiguousarray(arr)


def compute_thresholds(
    tasmax: Array,
    tasmin: Array,
    pr: Array,
    start_year: int,
) -> Thresholds:
    """Compute the day-of-year percentile thresholds from historical daily fields.

    Args:
        tasmax: Historical tasmax in K, float32, shape ``(cells, days)``, noleap calendar from 1 January of
            ``start_year``.
        tasmin: Historical tasmin in K, same layout.
        pr: Historical precipitation flux in kg m-2 s-1, same layout.
        start_year: Calendar year of the first day.

    Returns:
        Thresholds for WSDI (tasmax p90), CSDI (tasmin p10) and R95p (pr p95 in mm/day), each ``(365, cells)``.

    Raises:
        IndicesError: If shapes or dtypes disagree, or the series does not cover 1961-1990.
    """
    arrays = {
        "tasmax": _check_2d_float32("tasmax", tasmax),
        "tasmin": _check_2d_float32("tasmin", tasmin),
        "pr": _check_2d_float32("pr", pr),
    }
    shapes = {a.shape for a in arrays.values()}
    if len(shapes) != 1:
        raise IndicesError(f"historical arrays disagree in shape: { {k: v.shape for k, v in arrays.items()} }")
    first, last = BASE_PERIOD_YEARS
    lo = (first - start_year) * DAYS_PER_YEAR
    hi = (last + 1 - start_year) * DAYS_PER_YEAR
    n_days = tasmax.shape[1]
    if lo < 0 or hi > n_days:
        raise IndicesError(
            f"historical series of {n_days} days from {start_year} does not cover {first}-{last} (needs days {lo}:{hi})"
        )
    n_base_years = last + 1 - first
    n_cells = tasmax.shape[0]
    max_n = n_base_years * PERCENTILE_WINDOW
    outs: dict[str, Array] = {}
    for name, quantile_percent, scale in (
        ("tasmax", 90.0, 1.0),
        ("tasmin", 10.0, 1.0),
        ("pr", 95.0, float(KG_M2_S_TO_MM_DAY)),
    ):
        prev, nxt, gamma = _quantile_tables(quantile_percent / 100.0, max_n)
        out = np.empty((DAYS_PER_YEAR, n_cells), dtype=np.float64)
        _percentile_doy_kernel(arrays[name][:, lo:hi], n_base_years, prev, nxt, gamma, scale, out)
        outs[name] = out
    return Thresholds(tasmax_p90=outs["tasmax"], tasmin_p10=outs["tasmin"], pr_p95_mm_day=outs["pr"])


@njit(cache=True)
def _spell_days(mask_run: int, total: int) -> int:
    """Add a finished run of ``mask_run`` days to ``total`` when it is at least 6 days long."""
    if mask_run >= SPELL_MIN_DAYS:
        return total + mask_run
    return total


@njit(parallel=True, cache=True)
def _indices_kernel(
    tasmax: Array,
    tasmin: Array,
    tas: Array,
    pr: Array,
    th_tx: Array,
    th_tn: Array,
    th_pr: Array,
    out: Array,
    bad: Array,
) -> None:
    """Compute all indices cell by cell. ``out[k, year, cell]`` follows ``INDEX_NAMES``; thresholds are (cells, 365)."""
    n_cells, n_days = tasmax.shape
    n_years = out.shape[1]
    scale = np.float32(KG_M2_S_TO_MM_DAY)
    one = np.float32(1.0)
    ten = np.float32(10.0)
    for c in prange(n_cells):
        window = np.zeros(5, dtype=np.float32)  # last five daily amounts, bottleneck-style rolling sum
        asum = np.float32(0.0)
        seen = 0  # days pushed in the rolling window
        cond = np.zeros(DAYS_PER_YEAR, dtype=np.bool_)
        for y in range(n_years):
            d0 = y * DAYS_PER_YEAR
            d1 = min(d0 + DAYS_PER_YEAR, n_days)
            size = d1 - d0
            fd = 0
            su = 0
            idd = 0
            tr = 0
            txx = -np.inf
            tnn = np.inf
            wsdi = 0
            csdi = 0
            run_w = 0
            run_c = 0
            cdd = 0
            cwd = 0
            run_d = 0
            run_w2 = 0
            r95 = np.float32(0.0)
            sdii_sum = np.float32(0.0)
            sdii_n = 0
            r10 = 0
            rx5 = -np.inf
            for i in range(size):
                d = d0 + i
                tx = tasmax[c, d]
                tn = tasmin[c, d]
                ta = tas[c, d]
                p = pr[c, d] * scale
                if not (np.isfinite(tx) and np.isfinite(tn) and np.isfinite(ta) and np.isfinite(pr[c, d])):
                    bad[c] = 1
                if tn < _THR_273_15:
                    fd += 1
                if tx > _THR_298_15:
                    su += 1
                if tx < _THR_273_15:
                    idd += 1
                if tn > _THR_293_15:
                    tr += 1
                if tx > txx:
                    txx = float(tx)
                if tn < tnn:
                    tnn = float(tn)
                # warm / cold spells (runs reset at the year start because i restarts)
                if np.float64(tx) > th_tx[c, i]:
                    run_w += 1
                else:
                    wsdi = _spell_days(run_w, wsdi)
                    run_w = 0
                if np.float64(tn) < th_tn[c, i]:
                    run_c += 1
                else:
                    csdi = _spell_days(run_c, csdi)
                    run_c = 0
                cond[i] = ta >= _THR_278_15
                # precipitation
                if p < one:
                    run_d += 1
                    cdd = max(cdd, run_d)
                else:
                    run_d = 0
                if p > one:
                    run_w2 += 1
                    cwd = max(cwd, run_w2)
                else:
                    run_w2 = 0
                if p >= one:
                    sdii_sum = sdii_sum + p
                    sdii_n += 1
                if p >= ten:
                    r10 += 1
                if np.float64(p) > th_pr[c, i]:
                    r95 = r95 + p
                # Rx5day: rolling sum over the whole series
                slot = seen % 5
                asum = asum + (p - window[slot]) if seen >= 5 else asum + p
                window[slot] = p
                seen += 1
                if seen >= 5:
                    v = float(asum)
                    if v > rx5:
                        rx5 = v
            wsdi = _spell_days(run_w, wsdi)
            csdi = _spell_days(run_c, csdi)
            # growing season length
            beg = -1
            run = 0
            for i in range(min(GSL_MID_INDEX + GSL_WINDOW - 1, size)):
                if cond[i]:
                    run += 1
                    if run == GSL_WINDOW:
                        beg = i - GSL_WINDOW + 1
                        break
                else:
                    run = 0
            gsl = 0
            if beg >= 0:
                end = -1
                run = 0
                for i in range(GSL_MID_INDEX, size):
                    if not cond[i]:
                        run += 1
                        if run == GSL_WINDOW:
                            end = i - GSL_WINDOW + 1
                            break
                    else:
                        run = 0
                gsl = size - beg if end < 0 else end - beg
            out[0, y, c] = fd
            out[1, y, c] = su
            out[2, y, c] = idd
            out[3, y, c] = tr
            out[4, y, c] = gsl
            out[5, y, c] = txx
            out[6, y, c] = tnn
            out[7, y, c] = wsdi
            out[8, y, c] = csdi
            out[9, y, c] = rx5 if rx5 > -np.inf else np.nan
            out[10, y, c] = cdd
            out[11, y, c] = cwd
            out[12, y, c] = np.float64(r95)
            out[13, y, c] = 0.0 if sdii_n == 0 else np.float64(sdii_sum) / np.float64(sdii_n)
            out[14, y, c] = r10


def compute_indices(
    tasmax: Array,
    tasmin: Array,
    tas: Array,
    pr: Array,
    start_year: int,
    thresholds: Thresholds,
) -> dict[str, Array]:
    """Compute the 15 official ClimX indices for every cell and calendar year.

    ``start_year`` only labels the years: year ``k`` of the output is ``start_year + k``. The percentile thresholds
    do not depend on it.

    Args:
        tasmax: Daily maximum temperature in K, float32, shape ``(cells, days)``, noleap calendar starting on
            1 January. ``days`` need not be a multiple of 365.
        tasmin: Daily minimum temperature in K, same layout.
        tas: Daily mean temperature in K, same layout (the official code reads it for GSL).
        pr: Precipitation flux in kg m-2 s-1, same layout.
        start_year: Calendar year of the first day (kept for the caller's bookkeeping and sanity checks).
        thresholds: Output of :func:`compute_thresholds`.

    Returns:
        Mapping from index name (``INDEX_NAMES``) to a float64 array of shape ``(n_years, cells)``.

    Raises:
        IndicesError: If shapes, dtypes or threshold shapes are inconsistent, or an input value is not finite.
    """
    if start_year < 1:
        raise IndicesError(f"start_year must be positive, got {start_year}")
    arrays = [
        _check_2d_float32("tasmax", tasmax),
        _check_2d_float32("tasmin", tasmin),
        _check_2d_float32("tas", tas),
        _check_2d_float32("pr", pr),
    ]
    n_cells, n_days = arrays[0].shape
    if any(a.shape != (n_cells, n_days) for a in arrays):
        raise IndicesError(f"input arrays disagree in shape: {[a.shape for a in arrays]}")
    if n_days == 0:
        raise IndicesError("input arrays have no days")
    expected = (DAYS_PER_YEAR, n_cells)
    for name, th in (
        ("tasmax_p90", thresholds.tasmax_p90),
        ("tasmin_p10", thresholds.tasmin_p10),
        ("pr_p95_mm_day", thresholds.pr_p95_mm_day),
    ):
        if th.shape != expected:
            raise IndicesError(f"threshold {name}: expected shape {expected}, got {th.shape}")
    n_years = -(-n_days // DAYS_PER_YEAR)
    out: Array = np.empty((len(INDEX_NAMES), n_years, n_cells), dtype=np.float64)
    bad = np.zeros(n_cells, dtype=np.int8)
    _indices_kernel(
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[3],
        np.ascontiguousarray(thresholds.tasmax_p90.T),
        np.ascontiguousarray(thresholds.tasmin_p10.T),
        np.ascontiguousarray(thresholds.pr_p95_mm_day.T),
        out,
        bad,
    )
    if bad.any():
        raise IndicesError(f"non-finite input values in {int(bad.sum())} cells (first: {int(np.argmax(bad))})")
    return {name: out[k] for k, name in enumerate(INDEX_NAMES)}


def thread_count() -> int:
    """Return the number of numba threads the parallel kernels will use."""
    count: Any = get_num_threads()
    return int(count)
