"""Screen the GMST driver's timescales by leave-one-SSP-out on the lite files (global means are resolution-free)."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cxe.domain.driver import GhgConcentrations, fit_driver, ghg_erf  # noqa: E402

R = ROOT / "data/raw/archive/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
GHG = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]


def gmean(da: xr.DataArray) -> xr.DataArray:
    """Cos-latitude weighted global mean."""
    return da.weighted(np.cos(np.deg2rad(da.lat))).mean(("lat", "lon"))


def conc(ds: xr.Dataset) -> GhgConcentrations:
    """Greenhouse-gas concentrations of a lite file."""
    v = [ds[k].isel(forcing_scenario=0).values.astype(np.float64) for k in GHG]
    return GhgConcentrations(*v)


h1 = xr.open_dataset(f"{R}hist_train_1850_1931.nc")
h2 = xr.open_dataset(f"{R}hist_train_1932_2014.nc")
tas_h = np.concatenate([gmean(h.tas.isel(forcing_scenario=0)).groupby("time.year").mean().values for h in (h1, h2)])
ref = conc(h2)
erf_h = ghg_erf(ref, ref)
so2_h = gmean(h2.SO2.isel(forcing_scenario=0)).values.reshape(-1, 12).mean(1)
scale = so2_h.max()
so2_h = so2_h / scale
runs = {"hist": (tas_h, erf_h, so2_h, None, None)}
for s in ["ssp126", "ssp370", "ssp585"]:
    d = xr.open_dataset(f"{R}train_{s}.nc")
    t = gmean(d.tas.isel(forcing_scenario=0)).groupby("time.year").mean().values
    so2 = gmean(d.SO2.isel(forcing_scenario=0)).values.reshape(-1, 12).mean(1) / scale
    runs[s] = (t, ghg_erf(conc(d), ref), so2, erf_h, so2_h)
f = xr.open_dataset(f"{R}forcings_all.nc").sel(forcing_scenario="ssp245")
test = (
    None,
    ghg_erf(GhgConcentrations(*[f[k].values.astype(np.float64) for k in GHG]), ref),
    gmean(f.SO2).values.reshape(-1, 12).mean(1) / scale,
    erf_h,
    so2_h,
)
print("ERF 2100:", {k: round(float(v[1][-1]), 2) for k, v in runs.items()}, "ssp245", round(float(test[1][-1]), 2))
for tf in (2.0, 4.0, 8.0):
    for ts in (50.0, 100.0, 200.0, 400.0):
        rmse = []
        for hold in ("ssp126", "ssp370", "ssp585"):
            m = fit_driver([v for k, v in runs.items() if k != hold], tf, ts)
            g, *rest = runs[hold]
            p = m.predict(*rest)
            rmse.append(np.sqrt(np.mean((p - g) ** 2)))
            last = np.mean(p[-20:] - g[-20:])
            rmse.append(last)
        print(f"tau_fast={tf:4.0f} tau_slow={ts:4.0f}  rmse/bias-last20: " + " ".join(f"{x:+.3f}" for x in rmse))
m = fit_driver(list(runs.values()), 4.0, 200.0)
p = m.predict(*test[1:])
print("coef", np.round(m.coef, 3), "ssp245 GMST 2015, 2050, 2100:", np.round(p[[0, 35, 85]], 2))


def smooth(x: np.ndarray, half: int = 5) -> np.ndarray:
    """Centred running mean with shrinking edges."""
    return np.array([x[max(0, i - half) : i + half + 1].mean() for i in range(x.size)])


print("\nBracket interpolation, held-out SSP3-7.0 from SSP1-2.6 and SSP5-8.5 (driver fitted without SSP3-7.0):")
for tf, ts in ((4.0, 200.0), (8.0, 200.0)):
    m = fit_driver([v for k, v in runs.items() if k != "ssp370"], tf, ts)
    p = {k: m.predict(*runs[k][1:]) for k in ("ssp126", "ssp370", "ssp585")}
    w = (p["ssp370"] - p["ssp126"]) / (p["ssp585"] - p["ssp126"] + 1e-9)
    w = np.clip(w, 0, 1)
    est = smooth(runs["ssp126"][0]) + w * (smooth(runs["ssp585"][0]) - smooth(runs["ssp126"][0]))
    g = runs["ssp370"][0]
    print(
        f" tau {tf:.0f}/{ts:.0f}: regression rmse {np.sqrt(np.mean((p['ssp370'] - g) ** 2)):.3f} bias20 "
        f"{np.mean(p['ssp370'][-20:] - g[-20:]):+.3f} | interp rmse {np.sqrt(np.mean((est - g) ** 2)):.3f} "
        f"bias20 {np.mean(est[-20:] - g[-20:]):+.3f} | w 2050 {w[35]:.2f} 2100 {w[85]:.2f}"
    )
print(
    " noise floor: rmse of SSP3-7.0 GMST around its own 11-yr running mean "
    f"{np.sqrt(np.mean((smooth(runs['ssp370'][0]) - runs['ssp370'][0]) ** 2)):.3f}"
)
