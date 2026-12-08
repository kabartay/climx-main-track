"""Index engine backed by the exact re-implementation in ``cxe.indices.fast`` (same numbers as the hosts' code).

Thresholds are computed once from the historical fields of the engine's cells (1961-1990 base period); each call
then needs about 2 s for all 15 indices on 27,871 cells x 31,389 days with 4 threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cxe.domain.types import Array
from cxe.indices.fast import Thresholds, compute_indices, compute_thresholds


@dataclass
class FastIndexEngine:
    """Computes the 15 indices with ``cxe.indices.fast``.

    Attributes:
        historical: Historical daily fields of the same cells, (cells, days) float32 per variable.
        historical_start: First calendar year of ``historical``.
    """

    historical: dict[str, Array]
    historical_start: int
    _thresholds: Thresholds | None = field(default=None, init=False, repr=False)

    def compute(self, fields: dict[str, Array], start_year: int) -> dict[str, Array]:
        """Annual indices of one realization.

        Args:
            fields: ``tas``, ``tasmax``, ``tasmin``, ``pr`` arrays (cells, days) float32.
            start_year: First calendar year.

        Returns:
            Index name to array (years, cells) float64.
        """
        if self._thresholds is None:
            h = self.historical
            self._thresholds = compute_thresholds(h["tasmax"], h["tasmin"], h["pr"], self.historical_start)
        return compute_indices(
            fields["tasmax"], fields["tasmin"], fields["tas"], fields["pr"], start_year, self._thresholds
        )
