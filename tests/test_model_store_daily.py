"""Round trips of the saved model and the daily-field files on synthetic data (no competition data)."""

from pathlib import Path

import numpy as np
import xarray as xr

from cxe.adapters.daily_writer import write_daily_chunk
from cxe.adapters.model_store import SavedModel, load_model, save_model
from cxe.domain.driver import DriverModel
from cxe.domain.pattern import MonthlyPattern
from cxe.interfaces.pipeline import Settings, chunks


def _model(rng: np.random.Generator) -> SavedModel:
    mean = {v: MonthlyPattern(rng.normal(size=(2, 7, 12))) for v in ("tas", "pr")}
    log_std = {"tas": MonthlyPattern(rng.normal(size=(2, 7, 12)))}
    return SavedModel(
        Settings(members=3).to_dict(),
        DriverModel(8.0, 200.0, rng.normal(size=4)),
        mean,
        log_std,
        rng.integers(0, 10, size=(5, 3)),
        np.arange(10) // 5,
        np.arange(10) % 5,
        rng.normal(size=10),
    )


def test_model_round_trip(tmp_path: Path) -> None:
    model = _model(np.random.default_rng(0))
    save_model(tmp_path / "m", model)
    back = load_model(tmp_path / "m")
    assert back.settings == model.settings
    assert Settings(**back.settings) == Settings(members=3)
    np.testing.assert_array_equal(back.driver.coef, model.driver.coef)
    assert (back.driver.tau_fast, back.driver.tau_slow) == (8.0, 200.0)
    for v in model.mean:
        np.testing.assert_array_equal(back.mean[v].coef, model.mean[v].coef)
    np.testing.assert_array_equal(back.log_std["tas"].coef, model.log_std["tas"].coef)
    for name in ("templates", "pool_run", "pool_year", "pool_gmst"):
        np.testing.assert_array_equal(getattr(back, name), getattr(model, name))
    mean, log_std = back.patterns_for(2, 5)
    np.testing.assert_array_equal(mean["pr"].coef, model.mean["pr"].coef[:, 2:5])
    assert log_std["tas"].coef.shape == (2, 3, 12)


def test_chunks_cover_all_cells() -> None:
    ranges = chunks(2500, 1000)
    assert ranges == [(0, 1000), (1000, 2000), (2000, 2500)]


def test_daily_chunk_opens_with_xarray(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    fields = {v: rng.normal(size=(4, 730)).astype(np.float32) for v in ("tas", "tasmax", "tasmin", "pr")}
    path = tmp_path / "member_000" / "cells_00000.nc"
    write_daily_chunk(path, fields, np.linspace(-60, 60, 4), np.linspace(0, 90, 4), np.arange(4) * 7, 2015)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        assert ds["tas"].dims == ("cell", "time")
        np.testing.assert_array_equal(ds["pr"].values, fields["pr"])
        assert ds["time"].encoding.get("calendar", ds["time"].attrs.get("calendar")) == "noleap"
        assert ds["time"].size == 730
        np.testing.assert_array_equal(ds["cell_index"].values, np.arange(4) * 7)
