"""Choice of template years (analogs) for each target year and realization.

Every realization of a target year reuses the daily fields of one training year (the template) for all cells and
variables, so the same draws feed every index and cell (host ruling: only a plain mean over realizations is allowed
on index maps). Templates are training years whose forced GMST is close to the target's; in the first years after
2015 a share of members use the same calendar year of the training SSPs, which all branch from the same
historical state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array


@dataclass(frozen=True)
class AnalogConfig:
    """Settings of the template choice.

    Attributes:
        members: Realizations per target year.
        scale: Softness of the GMST distance weighting, in K (weight = exp(-|dG| / scale)).
        same_year_share: Share of members from the same calendar year of the SSP pool in the first target year.
        same_year_decay: E-folding time, in years, of that share.
    """

    members: int
    scale: float
    same_year_share: float
    same_year_decay: float


def systematic_counts(weights: Array, n: int, offset: float) -> Array:
    """Integer counts summing to ``n`` drawn by systematic resampling of normalised weights.

    Args:
        weights: Non-negative weights (sum > 0).
        n: Number of draws.
        offset: Position of the first draw in [0, 1).

    Returns:
        int array of counts, same length as ``weights``.

    Raises:
        DataError: If the weights do not have a positive sum.
    """
    total = float(weights.sum())
    if n == 0:
        return np.zeros(weights.size, dtype=np.int64)
    if not total > 0:
        raise DataError("systematic_counts: weights must have a positive sum")
    edges = np.cumsum(weights) / total
    points = (np.arange(n) + offset) / n
    idx = np.searchsorted(edges, points, side="right")
    return np.bincount(np.minimum(idx, weights.size - 1), minlength=weights.size)


def choose_templates(
    target_gmst: Array,
    target_years: Array,
    pool_gmst: Array,
    pool_years: Array,
    pool_is_ssp: Array,
    config: AnalogConfig,
    rng: np.random.Generator,
) -> Array:
    """Template pool index for every target year and member.

    Args:
        target_gmst: Forced GMST per target year (K).
        target_years: Calendar year per target year.
        pool_gmst: Forced GMST of each pool year (K).
        pool_years: Calendar year of each pool year.
        pool_is_ssp: True for pool years from a training SSP (candidates for same-year members).
        config: Template settings.
        rng: Random generator (only the systematic offsets and the member order are random).

    Returns:
        int array (target years, members) of pool indices.
    """
    out = np.empty((target_gmst.size, config.members), dtype=np.int64)
    for i, (g, year) in enumerate(zip(target_gmst, target_years, strict=True)):
        same = np.flatnonzero(pool_is_ssp & (pool_years == year))
        n_same = round(config.members * config.same_year_share * np.exp(-i / config.same_year_decay))
        n_same = n_same if same.size else 0
        chosen: list[Array] = []
        if n_same:
            counts = systematic_counts(np.ones(same.size), n_same, float(rng.random()))
            chosen.append(np.repeat(same, counts))
        weights = np.exp(-np.abs(pool_gmst - g) / config.scale)
        counts = systematic_counts(weights, config.members - n_same, float(rng.random()))
        chosen.append(np.repeat(np.arange(pool_gmst.size), counts))
        members = np.concatenate(chosen)
        out[i] = members[rng.permutation(members.size)]
    return out
