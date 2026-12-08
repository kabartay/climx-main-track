"""The hosts' official index code (``refs/ClimX/src/indices_xclim.py``) on land-cell arrays.

Arrays of shape (cells, days) on the noleap calendar become an ``xarray`` dataset with dims (time, cell) and the
units of the release (K, kg m-2 s-1); the official ``SELECTED_INDICES`` run on it with the historical 1961-1990
base period of the same cells, and ``format_indices`` reduces the monthly ones to years, exactly as the hosts'
pipeline does. This is the reference; a faster exact engine must reproduce it.
"""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from dataclasses import dataclass, field
from types import ModuleType

import cftime
import numpy as np
import xarray as xr

from cxe.adapters.official import CLIMX_REPO, INDEX_COLUMNS
from cxe.domain.errors import DataError
from cxe.domain.types import Array

UNITS = {"tas": "K", "tasmax": "K", "tasmin": "K", "pr": "kg m-2 s-1"}


def _modules() -> tuple[ModuleType, ModuleType]:
    if str(CLIMX_REPO) not in sys.path:
        sys.path.insert(0, str(CLIMX_REPO))
    return importlib.import_module("src.indices_xclim"), importlib.import_module("src.utils.indices_utils")


def noleap_times(start_year: int, n_days: int) -> Array:
    """Noon timestamps of a noleap daily series starting on 1 January.

    Args:
        start_year: First calendar year.
        n_days: Number of days.

    Returns:
        Object array of ``cftime.DatetimeNoLeap``.
    """
    units = f"days since {start_year}-01-01 12:00:00"
    out: Array = cftime.num2date(np.arange(n_days), units, calendar="noleap")
    return out


def to_dataset(fields: dict[str, Array], start_year: int) -> xr.Dataset:
    """Wrap (cells, days) arrays as a dataset with dims (time, cell).

    Args:
        fields: Variable name to array (cells, days).
        start_year: First calendar year.

    Returns:
        The dataset with release units.

    Raises:
        DataError: If the arrays differ in shape.
    """
    shapes = {v.shape for v in fields.values()}
    if len(shapes) != 1:
        raise DataError(f"to_dataset: arrays differ in shape {shapes}")
    cells, n_days = shapes.pop()
    time = noleap_times(start_year, n_days)
    data = {
        name: xr.DataArray(arr.T, dims=("time", "cell"), coords={"time": time}, attrs={"units": UNITS[name]})
        for name, arr in fields.items()
    }
    return xr.Dataset(data, coords={"cell": np.arange(cells)})


@dataclass
class OfficialIndexEngine:
    """Computes the 15 indices with the hosts' code for a fixed set of cells.

    Attributes:
        historical: Historical daily fields of the same cells, (cells, days) per variable.
        historical_start: First calendar year of ``historical``.
    """

    historical: dict[str, Array]
    historical_start: int
    _hist_ds: xr.Dataset | None = field(default=None, init=False, repr=False)

    def _baseline(self) -> xr.Dataset:
        if self._hist_ds is None:
            ds = to_dataset(self.historical, self.historical_start)
            self._hist_ds = ds.sel(time=slice("1961-01-01", "1990-12-31")).load()
        return self._hist_ds

    def compute(self, fields: dict[str, Array], start_year: int) -> dict[str, Array]:
        """Annual indices of one realization.

        Args:
            fields: ``tas``, ``tasmax``, ``tasmin``, ``pr`` arrays (cells, days).
            start_year: First calendar year.

        Returns:
            Index name to array (years, cells) float64.
        """
        indices, utils = _modules()
        ds = to_dataset(fields, start_year)
        hist = self._baseline()
        out: dict[str, xr.DataArray] = {}
        indices._PERCENTILE_CACHE.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, func in indices.SELECTED_INDICES.items():
                kwargs = {"historical_data_path": hist} if "historical_data_path" in func.__code__.co_varnames else {}
                out[name] = func(ds, **kwargs).load()
            cwd = os.getcwd()
            try:
                os.chdir(os.environ.get("TMPDIR", "/tmp"))
                formatted = utils.format_indices(out, "cxe", "cxe", save_indices=False)
            finally:
                os.chdir(cwd)
        return {
            name: np.asarray(formatted[name].transpose("time", "cell").values, dtype=np.float64)
            for name in INDEX_COLUMNS
        }
