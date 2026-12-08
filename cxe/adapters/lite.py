"""Global-mean inputs of the driver from the Kaggle lite files (global means do not need the native grid)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from cxe.domain.driver import GhgConcentrations, ghg_erf
from cxe.domain.types import Array

LITE = Path(__file__).resolve().parents[2] / "data" / "raw" / "archive"
PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
GHG = ("CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC")
TRAINING_SSPS = ("ssp126", "ssp370", "ssp585")


@dataclass(frozen=True)
class RunForcing:
    """Annual driver inputs of one run.

    Attributes:
        name: ``historical`` or an SSP name.
        start_year: First calendar year.
        gmst: Annual cos-latitude weighted global-mean tas (K), None for the test scenario.
        erf: Greenhouse-gas ERF per year (W m-2).
        so2: Global-mean SO2 per year, scaled by the historical maximum.
    """

    name: str
    start_year: int
    gmst: Array | None
    erf: Array
    so2: Array


def _gmean(da: xr.DataArray) -> xr.DataArray:
    return da.weighted(np.cos(np.deg2rad(da.lat))).mean(("lat", "lon"))


def _conc(ds: xr.Dataset) -> GhgConcentrations:
    return GhgConcentrations(*[np.asarray(ds[k].values, dtype=np.float64).ravel() for k in GHG])


def _annual_so2(ds: xr.Dataset) -> Array:
    out: Array = _gmean(ds.SO2).values.reshape(-1, 12).mean(axis=1)
    return out


def load_driver_inputs(root: Path = LITE) -> dict[str, RunForcing]:
    """Driver inputs of the historical run, the three training SSPs and SSP2-4.5.

    Args:
        root: Directory of the lite files.

    Returns:
        Run name to its inputs.
    """
    h1 = xr.open_dataset(root / f"{PREFIX}hist_train_1850_1931.nc").isel(forcing_scenario=0)
    h2 = xr.open_dataset(root / f"{PREFIX}hist_train_1932_2014.nc").isel(forcing_scenario=0)
    gmst_h = np.concatenate([_gmean(h.tas).groupby("time.year").mean().values for h in (h1, h2)])
    ref = _conc(h2)
    so2_h = _annual_so2(h2)
    scale = float(so2_h.max())
    runs = {"historical": RunForcing("historical", 1850, gmst_h, ghg_erf(ref, ref), so2_h / scale)}
    for name in TRAINING_SSPS:
        d = xr.open_dataset(root / f"{PREFIX}train_{name}.nc").isel(forcing_scenario=0)
        gmst = _gmean(d.tas).groupby("time.year").mean().values
        runs[name] = RunForcing(name, 2015, gmst, ghg_erf(_conc(d), ref), _annual_so2(d) / scale)
    f = xr.open_dataset(root / f"{PREFIX}forcings_all.nc").sel(forcing_scenario="ssp245")
    runs["ssp245"] = RunForcing("ssp245", 2015, None, ghg_erf(_conc(f), ref), _annual_so2(f) / scale)
    return runs
