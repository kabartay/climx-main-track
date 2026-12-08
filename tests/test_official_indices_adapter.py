"""The (cells, days) wrapper gives the same indices as the official code on the lite lat/lon grid."""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from cxe.adapters.official import CLIMX_REPO
from cxe.adapters.official_indices import OfficialIndexEngine

LITE = Path(__file__).resolve().parents[1] / "data/raw/archive/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
VARS = ["tas", "tasmax", "tasmin", "pr"]


@pytest.mark.data
@pytest.mark.skipif(not Path(f"{LITE}train_ssp126.nc").exists(), reason="lite data absent")
def test_wrapper_matches_direct_call():
    sys.path.insert(0, str(CLIMX_REPO))
    from src import indices_xclim as official
    from src.utils.indices_utils import format_indices

    hist = xr.open_dataset(f"{LITE}hist_train_1932_2014.nc")[VARS].isel(forcing_scenario=0, drop=True)
    ds = xr.open_dataset(f"{LITE}train_ssp126.nc")[VARS].isel(forcing_scenario=0, drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = {}
        for name, func in official.SELECTED_INDICES.items():
            kw = {"historical_data_path": hist} if "historical_data_path" in func.__code__.co_varnames else {}
            direct[name] = func(ds, **kw).load()
        os.chdir("/tmp")
        direct = format_indices(direct, "t", "t", save_indices=False)

    def flat(d: xr.Dataset, v: str) -> np.ndarray:
        return d[v].values.reshape(d[v].shape[0], -1).T

    engine = OfficialIndexEngine({v: flat(hist, v) for v in VARS}, 1932)
    ours = engine.compute({v: flat(ds, v) for v in VARS}, 2015)
    for name, da in direct.items():
        ref = da.values.reshape(da.shape[0], -1)
        np.testing.assert_allclose(ours[name], ref, rtol=1e-6, atol=1e-9, err_msg=name)
