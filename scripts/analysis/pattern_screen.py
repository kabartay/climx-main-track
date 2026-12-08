"""Screen per-cell pattern variants on the monthly statistics of a held-out SSP, without computing indices.

For each fold (hold one SSP out), the monthly mean (log mean for pr) and log std of each variable are fitted per cell
and month on the historical run and the two other SSPs, then predicted for the held-out SSP from its forced GMST.
Reported per variable and statistic, on the annual mean of the monthly statistic over the 86 years:

- ``err``: sum over cells of the squared error over sum of the truth's variance (lower is better; the truth's own
  year-to-year noise sets a floor that no variant can beat);
- ``lev``: the level part of the error, observed over the white-noise expectation (1 = only noise);
- ``tre``: the same for the linear trend.

The ``oracle`` variant fits on all three SSPs, including the held-out one (diagnostic only): it shows how much of the
error a GMST-linear pattern cannot remove even when it has seen the scenario.

Usage: .venv/bin/python scripts/analysis/pattern_screen.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate import HIST_START, HIST_STEM, SSP_STEMS, sample_cells  # noqa: E402

from cxe.adapters.aerosol import regional_annual  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.domain.driver import exp_filter, fit_driver  # noqa: E402
from cxe.domain.pattern import fit_monthly_pattern, monthly_stat  # noqa: E402
from cxe.domain.types import Array  # noqa: E402

VARS = ("tas", "tasmax", "tasmin", "pr")


def stats_of(store: LandStore, stem: str, cells: Array) -> dict[str, Array]:
    """Monthly mean (log mean for pr) and log std per variable, (cells, years, 12)."""
    out: dict[str, Array] = {}
    for v in VARS:
        d = np.asarray(store.daily(stem, v)[cells], dtype=np.float64)
        n = d.shape[1] // 365 * 365
        d = d[:, :n]
        out[f"{v}:mean"] = monthly_stat(d, "logmean" if v == "pr" else "mean")
        if v != "pr":
            out[f"{v}:lstd"] = np.log(np.maximum(monthly_stat(d, "std"), 1e-6))
    return out


def ratios(res: Array) -> tuple[float, float]:
    """Level and trend error over their white-noise expectation, summed over cells. ``res`` is (years, cells)."""
    n = res.shape[0]
    t = np.arange(n) - (n - 1) / 2
    st2 = float(np.sum(t**2))
    m = res.mean(0)
    s = (t[:, None] * (res - m)).sum(0) / st2
    e = res - m - s * t[:, None]
    s2 = e.var(0, ddof=2)
    return float(np.sum(m**2) / np.sum(s2 / n)), float(np.sum(s**2) / np.sum(s2 / st2))


def main() -> None:
    """Print the screen."""
    store = LandStore()
    cells, regions, _ = sample_cells(8, seed=12345)
    aer: dict[str, Array] = {}
    forcing = load_driver_inputs()
    hist_f = forcing["historical"]
    offset = HIST_START - hist_f.start_year
    stats = {"historical": stats_of(store, HIST_STEM, cells)}
    for n, stem in SSP_STEMS.items():
        stats[n] = stats_of(store, stem, cells)
    print("loaded", flush=True)

    def make_driver(names: list[str]) -> Callable[[str], Array]:
        runs = [(hist_f.gmst, hist_f.erf, hist_f.so2, None, None)]
        runs += [(forcing[n].gmst, forcing[n].erf, forcing[n].so2, hist_f.erf, hist_f.so2) for n in names]
        drv = fit_driver(runs, 8.0, 200.0)

        def g(name: str) -> Array:
            f = forcing[name]
            h = name != "historical"
            out: Array = drv.predict(f.erf, f.so2, hist_f.erf if h else None, hist_f.so2 if h else None)
            return out

        return g

    def design(kind: str, g: Callable[[str], Array], name: str) -> Array:
        """Predictor rows of a run for one variant (historical rows trimmed to the stored years)."""
        gm = g(name)
        cols = [np.ones_like(gm), gm]
        if kind.startswith("slow"):
            tau = float(kind[4:])
            gh = g("historical")
            slow = exp_filter(gm, tau, None if name == "historical" else gh)
            cols.append(slow)
        x = np.column_stack(cols)
        x = x[offset:] if name == "historical" else x
        x = x[: stats[name]["tas:mean"].shape[1]]
        if kind.startswith("aer"):
            term = regional(kind[3:], name)[: x.shape[0]]  # (years, cells)
            x = np.concatenate([np.repeat(x[:, None, :], term.shape[1], axis=1), term[:, :, None]], axis=2)
        return x

    def regional(var: str, name: str) -> Array:
        """Filtered (tau 8 y) AR6-region mean of an aerosol at each sampled cell, scaled by its historical max."""
        if var not in aer:
            h, codes = regional_annual("historical", var)
            aer[var] = h
            aer[var + ":col"] = np.searchsorted(codes, regions)
            aer[var + ":scale"] = np.array(np.abs(h).max())
        key = f"{var}:{name}"
        if key not in aer:
            series = (aer[var] if name == "historical" else regional_annual(name, var)[0]) / aer[var + ":scale"]
            hist = None if name == "historical" else aer[var] / aer[var + ":scale"]
            filt = np.column_stack(
                [exp_filter(series[:, j], 8.0, None if hist is None else hist[:, j]) for j in range(series.shape[1])]
            )
            aer[key] = filt[:, aer[var + ":col"]]
        out: Array = aer[key]
        return out

    variants = {
        "base": ("lin", False, False),
        "sspfit": ("lin", False, True),
        "aerSO2": ("aerSO2", False, False),
        "aerSO4": ("aerSO4_PR", False, False),
        "aerBC": ("aerBC_AX", False, False),
        "oracle": ("lin", True, False),
    }
    for hold in SSP_STEMS:
        train = [n for n in SSP_STEMS if n != hold]
        g = make_driver(train)
        print(f"\nhold {hold}: variant  " + "  ".join(f"{k:>18s}" for k in stats["historical"]))
        for vname, (kind, oracle, ssp_only) in variants.items():
            fit_names = ([] if ssp_only else ["historical"]) + train + ([hold] if oracle else [])
            x = np.concatenate([design(kind, g, n) for n in fit_names])
            xt = design(kind, g, hold)
            cells_out = []
            for key in stats["historical"]:
                y = np.concatenate([stats[n][key] for n in fit_names], axis=1)
                pat = fit_monthly_pattern(y, x, ridge=1e-3 if kind != "lin" else 0.0)
                pred = pat.evaluate(xt).mean(-1).T  # (years, cells)
                truth = stats[hold][key].mean(-1).T
                res = truth - pred
                err = float(np.sum(res**2) / np.sum((truth - truth.mean(0)) ** 2))
                lev, tre = ratios(res)
                cells_out.append(f"{err:6.3f} {lev:5.1f} {tre:5.1f}")
            print(f"  {vname:7s} " + "  ".join(cells_out), flush=True)


if __name__ == "__main__":
    main()
