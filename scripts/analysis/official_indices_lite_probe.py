"""Probe: official indices on one lite training scenario, to see their units and ranges next to the sample file."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refs" / "ClimX"))
from src import indices_xclim as I  # noqa: E402
from src.utils.indices_utils import format_indices  # noqa: E402

RAW = ROOT / "data" / "raw" / "archive" / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
VARS = ["tas", "tasmax", "tasmin", "pr"]
hist = xr.open_dataset(f"{RAW}hist_train_1932_2014.nc")[VARS].isel(forcing_scenario=0, drop=True)
ds = xr.open_dataset(f"{RAW}train_ssp126.nc")[VARS].isel(forcing_scenario=0, drop=True)
out = {}
for name, func in I.SELECTED_INDICES.items():
    t0 = time.time()
    kwargs = {"historical_data_path": hist} if "historical_data_path" in func.__code__.co_varnames else {}
    out[name] = func(ds, **kwargs).load()
    print(f"{name:7s} {time.time() - t0:6.1f}s dims={dict(out[name].sizes)}", flush=True)
import os  # noqa: E402

os.chdir("/private/tmp")
out = format_indices(out, "probe", "probe", save_indices=False)
sample = pd.read_parquet(ROOT / "data" / "raw" / "sample_submission.parquet")
for name, da in out.items():
    v = da.values
    print(
        f"{name:7s} n_years={da.sizes['time']:3d} mean={np.nanmean(v):12.5g} max={np.nanmax(v):12.5g}"
        f" | sample mean={sample[name].mean():12.5g} max={sample[name].max():12.5g}"
    )
