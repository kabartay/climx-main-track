"""The 365-day (noleap) calendar of NorESM2-MM daily output."""

from __future__ import annotations

import numpy as np

from cxe.domain.types import Array

DAYS_PER_YEAR = 365
MONTH_LENGTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_STARTS = np.concatenate([[0], np.cumsum(MONTH_LENGTHS)[:-1]])
MID_MONTH = MONTH_STARTS + (MONTH_LENGTHS - 1) / 2.0  # day-of-year (0-based) of each month's centre
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_LENGTHS)


def day_year_index(n_days: int) -> Array:
    """Year offset (0-based from the first year) of each day of a series that starts on 1 January.

    Args:
        n_days: Number of days.

    Returns:
        int array (n_days,).
    """
    return np.arange(n_days) // DAYS_PER_YEAR


def day_of_year(n_days: int) -> Array:
    """Day of year (0-based) of each day of a series that starts on 1 January.

    Args:
        n_days: Number of days.

    Returns:
        int array (n_days,).
    """
    return np.arange(n_days) % DAYS_PER_YEAR


def monthly_to_daily_weights() -> Array:
    """Periodic linear interpolation weights from 12 mid-month values to 365 days.

    Returns:
        Array (365, 12): daily value = weights @ monthly values; rows sum to one.
    """
    w = np.zeros((DAYS_PER_YEAR, 12))
    for d in range(DAYS_PER_YEAR):
        # Locate the mid-month points around day d on a periodic axis.
        pos = (d - MID_MONTH[0]) % DAYS_PER_YEAR
        anchors = (MID_MONTH - MID_MONTH[0]) % DAYS_PER_YEAR
        k = int(np.searchsorted(anchors, pos, side="right") - 1)
        k_next = (k + 1) % 12
        start = anchors[k]
        end = anchors[k_next] if k_next != 0 else DAYS_PER_YEAR
        frac = (pos - start) / (end - start)
        w[d, k] += 1.0 - frac
        w[d, k_next] += frac
    return w
