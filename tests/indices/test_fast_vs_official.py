"""The fast indices must reproduce the host's official xclim code exactly (lite data and boundary cases)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from cxe.indices import INDEX_NAMES, IndicesError, Thresholds, compute_indices, compute_thresholds

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refs" / "ClimX"))
ARCHIVE = ROOT / "data" / "raw" / "archive"
PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
VARS = ("tas", "tasmax", "tasmin", "pr")
UNITS = {"tas": "K", "tasmax": "K", "tasmin": "K", "pr": "kg m-2 s-1"}
Y = 365


def _official_indices(data: dict[str, np.ndarray], hist: xr.Dataset, start_year: int) -> dict[str, np.ndarray]:
    """Run the host's code on ``data`` (cells, days) and return (years, cells) float64 arrays per index."""
    from src import indices_xclim as official
    from src.utils.indices_utils import format_indices

    n_cells, n_days = data["tas"].shape
    time = xr.date_range(f"{start_year}-01-01", periods=n_days, freq="D", calendar="noleap", use_cftime=True)
    ds = xr.Dataset(
        {v: (("time", "cell"), data[v].T.copy(), {"units": UNITS[v]}) for v in VARS},
        coords={"time": time, "cell": np.arange(n_cells)},
    )
    out = {}
    for name, func in official.SELECTED_INDICES.items():
        kwargs = {"historical_data_path": hist} if "historical_data_path" in func.__code__.co_varnames else {}
        out[name] = func(ds, **kwargs).load()
    out = format_indices(out, "test", "test", save_indices=False)
    return {k: v.transpose("time", "cell").values.astype(np.float64) for k, v in out.items()}


def _hist_dataset(hist: dict[str, np.ndarray], start_year: int) -> xr.Dataset:
    n_cells, n_days = hist["tas"].shape
    time = xr.date_range(f"{start_year}-01-01", periods=n_days, freq="D", calendar="noleap", use_cftime=True)
    return xr.Dataset(
        {v: (("time", "cell"), hist[v].T.copy(), {"units": UNITS[v]}) for v in VARS},
        coords={"time": time, "cell": np.arange(n_cells)},
    )


def _fast(data: dict[str, np.ndarray], thr: Thresholds, start_year: int) -> dict[str, np.ndarray]:
    return compute_indices(data["tasmax"], data["tasmin"], data["tas"], data["pr"], start_year, thr)


def _assert_equal(fast: dict[str, np.ndarray], ref: dict[str, np.ndarray], label: str) -> dict[str, float]:
    diffs = {}
    for name in INDEX_NAMES:
        assert fast[name].shape == ref[name].shape, f"{label} {name}: shape {fast[name].shape} vs {ref[name].shape}"
        diffs[name] = float(np.nanmax(np.abs(fast[name] - ref[name])))
    print(label, {k: v for k, v in diffs.items()})
    for name, diff in diffs.items():
        assert diff == 0.0, f"{label} {name}: max abs difference {diff}"
    return diffs


# ---------------------------------------------------------------------------------------------------------------------
# Lite data: 12 x 18 grid, four scenarios
# ---------------------------------------------------------------------------------------------------------------------
LITE_FILES = {
    "hist": ARCHIVE / f"{PREFIX}hist_train_1932_2014.nc",
    "ssp126": ARCHIVE / f"{PREFIX}train_ssp126.nc",
    "ssp370": ARCHIVE / f"{PREFIX}train_ssp370.nc",
    "ssp585": ARCHIVE / f"{PREFIX}train_ssp585.nc",
}


def _load_lite(key: str) -> tuple[xr.Dataset, dict[str, np.ndarray]]:
    ds = xr.open_dataset(LITE_FILES[key])[list(VARS)].isel(forcing_scenario=0, drop=True).load()
    flat = {
        v: np.ascontiguousarray(ds[v].transpose("lat", "lon", "time").values.reshape(-1, ds.sizes["time"]))
        for v in VARS
    }
    return ds, flat


@pytest.fixture(scope="module")
def lite_hist() -> tuple[xr.Dataset, dict[str, np.ndarray], Thresholds]:
    ds, flat = _load_lite("hist")
    return ds, flat, compute_thresholds(flat["tasmax"], flat["tasmin"], flat["pr"], 1932)


@pytest.mark.data
@pytest.mark.parametrize("scenario", ["hist", "ssp126", "ssp370", "ssp585"])
def test_lite_scenarios_match_official(scenario, lite_hist, tmp_path, monkeypatch):
    if not all(p.exists() for p in LITE_FILES.values()):
        pytest.skip("lite data not in data/raw/archive")
    monkeypatch.chdir(tmp_path)  # format_indices creates a results directory in the cwd
    hist_ds, _, thr = lite_hist
    if scenario == "hist":
        ds, flat = lite_hist[0], lite_hist[1]
        start = 1932
    else:
        ds, flat = _load_lite(scenario)
        start = 2015
    # the official code takes (time, lat, lon); flatten identically to the fast layout
    ref = {
        k: v.transpose("time", "lat", "lon").values.reshape(v.sizes["time"], -1).astype(np.float64)
        for k, v in _official_lite(ds, hist_ds).items()
    }
    _assert_equal(_fast(flat, thr, start), ref, scenario)


def _official_lite(ds: xr.Dataset, hist: xr.Dataset) -> dict[str, xr.DataArray]:
    from src import indices_xclim as official
    from src.utils.indices_utils import format_indices

    out = {}
    for name, func in official.SELECTED_INDICES.items():
        kwargs = {"historical_data_path": hist} if "historical_data_path" in func.__code__.co_varnames else {}
        out[name] = func(ds, **kwargs).load()
    return format_indices(out, "test", "test", save_indices=False)


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic boundary cases
# ---------------------------------------------------------------------------------------------------------------------
HIST_YEARS = 30  # 1961-1990 exactly
HIST_START = 1961


def _seasonal(n_days: int, mean: float, amp: float) -> np.ndarray:
    doy = np.arange(n_days) % Y
    return mean + amp * np.sin(2 * np.pi * doy / Y)


def _random_fields(rng: np.random.Generator, n_cells: int, n_days: int) -> dict[str, np.ndarray]:
    """Plausible daily fields: seasonal temperatures with noise and gamma-distributed precipitation."""
    base = _seasonal(n_days, 285.0, 12.0)[None, :]
    tas = base + rng.normal(0, 3, (n_cells, n_days))
    tasmax = tas + 4 + np.abs(rng.normal(0, 1, (n_cells, n_days)))
    tasmin = tas - 4 - np.abs(rng.normal(0, 1, (n_cells, n_days)))
    wet = rng.random((n_cells, n_days)) < 0.5
    pr = np.where(wet, rng.gamma(0.6, 6.0, (n_cells, n_days)), 0.0) / 86400
    return {
        "tas": tas.astype(np.float32),
        "tasmax": tasmax.astype(np.float32),
        "tasmin": tasmin.astype(np.float32),
        "pr": pr.astype(np.float32),
    }


def _pr_exact(mm_per_day: float) -> np.float32:
    """Return the float32 flux whose float32 product with 86400 equals ``mm_per_day`` exactly."""
    p = np.float32(mm_per_day / 86400)
    for _ in range(4):
        if np.float32(p * np.float32(86400)) == np.float32(mm_per_day):
            return p
        p = np.nextafter(p, np.float32(np.inf))
    pytest.fail(f"no float32 flux maps to {mm_per_day} mm/day")


def _run_case(data: dict[str, np.ndarray], hist: dict[str, np.ndarray], label: str, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    n_cells = data["tas"].shape[0]
    hist = {k: v[:n_cells] for k, v in hist.items()}
    thr = compute_thresholds(hist["tasmax"], hist["tasmin"], hist["pr"], HIST_START)
    ref = _official_indices(data, _hist_dataset(hist, HIST_START), 2015)
    _assert_equal(_fast(data, thr, 2015), ref, label)


@pytest.fixture(scope="module")
def synthetic_hist() -> dict[str, np.ndarray]:
    return _random_fields(np.random.default_rng(1), 6, HIST_YEARS * Y)


def test_partial_last_year_and_random_fields(synthetic_hist, tmp_path, monkeypatch):
    n_days = 5 * Y - 1  # ends on 30 December like the SSP series
    data = _random_fields(np.random.default_rng(2), 4, n_days)
    _run_case(data, synthetic_hist, "random-partial", tmp_path, monkeypatch)


def test_pr_exactly_one_mm_per_day(synthetic_hist, tmp_path, monkeypatch):
    n_days = 3 * Y
    data = _random_fields(np.random.default_rng(3), 3, n_days)
    one = _pr_exact(1.0)
    ten = _pr_exact(10.0)
    # cell 0: dry run of 4, then 3 days of exactly 1 mm/day, then dry run of 5; wet run broken by an exact 1 mm/day day
    data["pr"][0, 10:14] = 0.0
    data["pr"][0, 14:17] = one
    data["pr"][0, 17:22] = 0.0
    data["pr"][0, 40:46] = _pr_exact(2.0)
    data["pr"][0, 43] = one
    # cell 1: exactly 10 mm/day days (R10mm uses >=), a year wholly without wet days (SDII 0), a one-day run
    data["pr"][1, 5:9] = ten
    data["pr"][1, Y : 2 * Y] = 0.0
    data["pr"][1, Y + 100] = one
    # cell 2: slightly below and above 1 mm/day
    data["pr"][2, 20:23] = np.nextafter(one, np.float32(0))
    data["pr"][2, 23:26] = np.nextafter(one, np.float32(1))
    _run_case(data, synthetic_hist, "pr-boundary", tmp_path, monkeypatch)


def test_temperature_thresholds_exactly_hit(synthetic_hist, tmp_path, monkeypatch):
    n_days = 2 * Y
    data = _random_fields(np.random.default_rng(4), 3, n_days)
    for cell, (tx, tn, ta) in enumerate(((298.15, 273.15, 278.15), (293.15, 293.15, 278.15), (273.15, 273.15, 278.15))):
        data["tasmax"][cell, 100:110] = np.float32(tx)
        data["tasmin"][cell, 100:110] = np.float32(tn)
        data["tasmin"][cell, 120:130] = np.float32(293.15)
        data["tas"][cell, 100:110] = np.float32(ta)
        data["tasmax"][cell, 200:204] = np.float32(273.15)
    # neighbours of the float32 thresholds
    for off, val in (
        (0, np.nextafter(np.float32(298.15), np.float32(0))),
        (1, np.nextafter(np.float32(298.15), np.float32(400))),
    ):
        data["tasmax"][off, 300:305] = val
    _run_case(data, synthetic_hist, "temperature-boundary", tmp_path, monkeypatch)


def test_growing_season_boundaries(synthetic_hist, tmp_path, monkeypatch):
    n_days = 3 * Y - 1
    data = _random_fields(np.random.default_rng(5), 5, n_days)
    cold, warm = np.float32(270.0), np.float32(283.0)
    five_c = np.float32(278.15)
    for c in range(5):
        data["tas"][c, :] = cold
    # cell 0: warm from day 100 to 300 in year 0 (start and end), no end in year 1 (warm until the series ends)
    data["tas"][0, 100:300] = warm
    data["tas"][0, Y + 150 :] = warm
    # cell 1: a run of exactly 5 warm days (no season) and one of exactly 6 days at the threshold value
    data["tas"][1, 50:55] = warm
    data["tas"][1, Y + 60 : Y + 66] = five_c
    # cell 2: start on day 180 (run must begin before 1 July), another cell starts on day 181
    data["tas"][2, 180:260] = warm
    data["tas"][3, 181:260] = warm
    # cell 4: season with a 5-day cold gap (no end) then a 6-day gap after 1 July
    data["tas"][4, 100:400] = warm
    data["tas"][4, 200:205] = cold
    data["tas"][4, Y + 100 : Y + 300] = warm
    data["tas"][4, Y + 250 : Y + 256] = cold
    _run_case(data, synthetic_hist, "gsl-boundary", tmp_path, monkeypatch)


def test_spells_across_year_ends_and_exact_lengths(tmp_path, monkeypatch):
    hist = _random_fields(np.random.default_rng(6), 4, HIST_YEARS * Y)
    thr = compute_thresholds(hist["tasmax"], hist["tasmin"], hist["pr"], HIST_START)
    n_days = 4 * Y - 1
    data = _random_fields(np.random.default_rng(7), 4, n_days)
    # start from quiet fields: below the p90 / above the p10 everywhere
    doy = np.arange(n_days) % Y
    quiet_tx = (thr.tasmax_p90[doy, :].T - 5).astype(np.float32)
    quiet_tn = (thr.tasmin_p10[doy, :].T + 5).astype(np.float32)
    data["tasmax"] = quiet_tx.copy()
    data["tasmin"] = quiet_tn.copy()
    data["tas"] = (0.5 * (quiet_tx + quiet_tn)).astype(np.float32)

    def hot(cell: int, start: int, length: int) -> None:
        idx = np.arange(start, start + length)
        data["tasmax"][cell, idx] = (thr.tasmax_p90[idx % Y, cell] + 1).astype(np.float32)

    def cold(cell: int, start: int, length: int) -> None:
        idx = np.arange(start, start + length)
        data["tasmin"][cell, idx] = (thr.tasmin_p10[idx % Y, cell] - 1).astype(np.float32)

    # cell 0: 8 hot days straddling the end of year 0 (5 + 3: neither counts); exactly 6 hot days mid year 1
    hot(0, Y - 5, 8)
    hot(0, Y + 100, 6)
    hot(0, 2 * Y + 100, 5)
    # cell 1: 6 hot days ending on the last day of year 1, 6 starting on the first day of year 2, one 12-day spell
    hot(1, 2 * Y - 6, 6)
    hot(1, 2 * Y, 6)
    hot(1, 3 * Y + 200, 12)
    # cold spells likewise
    cold(2, Y - 3, 6)
    cold(2, 2 * Y - 6, 6)
    cold(2, 3 * Y + 10, 7)
    cold(3, 0, 6)
    cold(3, n_days - 6, 6)  # last partial year ends on its final day
    _run_case_with_thr(data, hist, thr, "spell-boundary", tmp_path, monkeypatch)


def _run_case_with_thr(data, hist, thr, label, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    ref = _official_indices(data, _hist_dataset(hist, HIST_START), 2015)
    _assert_equal(_fast(data, thr, 2015), ref, label)


def test_percentile_boundary_with_constant_history(tmp_path, monkeypatch):
    """With a constant history the percentile equals the data value; equal values are not above or below."""
    n_cells = 3
    hist = {
        "tas": np.full((n_cells, HIST_YEARS * Y), 285.0, np.float32),
        "tasmax": np.full((n_cells, HIST_YEARS * Y), 300.0, np.float32),
        "tasmin": np.full((n_cells, HIST_YEARS * Y), 270.0, np.float32),
        "pr": np.full((n_cells, HIST_YEARS * Y), _pr_exact(2.0), np.float32),
    }
    data = {k: np.full((n_cells, 2 * Y), v[0, 0], np.float32) for k, v in hist.items()}
    data["tasmax"][0, 50:60] = np.float32(300.0) + np.float32(0.001)
    data["tasmax"][1, 50:60] = np.float32(300.0)
    data["tasmin"][0, 50:60] = np.float32(270.0) - np.float32(0.001)
    data["tasmin"][1, 50:60] = np.float32(270.0)
    data["pr"][0, 70:80] = np.nextafter(data["pr"][0, 0], np.float32(1))
    data["pr"][1, 70:80] = data["pr"][1, 0]
    data["pr"][2, 70:80] = np.nextafter(data["pr"][0, 0], np.float32(0))
    _run_case(data, hist, "percentile-constant", tmp_path, monkeypatch)


def test_input_validation():
    cells, days = 2, 4 * Y
    good = np.zeros((cells, days), np.float32)
    thr = Thresholds(*(np.zeros((Y, cells)) for _ in range(3)))
    with pytest.raises(IndicesError, match="float32"):
        compute_indices(good.astype(np.float64), good, good, good, 2015, thr)
    with pytest.raises(IndicesError, match="shape"):
        compute_indices(good, good, good, good[:, :-1], 2015, thr)
    with pytest.raises(IndicesError, match="threshold"):
        compute_indices(good, good, good, good, 2015, Thresholds(*(np.zeros((Y, 3)) for _ in range(3))))
    bad = good.copy()
    bad[1, 7] = np.nan
    with pytest.raises(IndicesError, match="non-finite"):
        compute_indices(bad, good, good, good, 2015, thr)
    with pytest.raises(IndicesError, match="cover"):
        compute_thresholds(good, good, good, 2015)
