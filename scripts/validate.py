"""Leave-one-SSP-out validation of the analog emulator on a stratified sample of native land cells.

Usage::

    .venv/bin/python scripts/validate.py --hold ssp370 --members 16 --per-region 8 --tag v1

Fits the driver and the emulator without the held-out SSP, emulates it from its forcings, computes the indices
with the official code and scores them with the region-wise nNSE on the sampled cells (cos-latitude weights within
AR6 regions, equal mean over regions and indices). Results go to ``runs/validate/<tag>__<hold>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cxe.adapters.aerosol import regional_annual  # noqa: E402
from cxe.adapters.fast_engine import FastIndexEngine  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.adapters.official import region_mask  # noqa: E402
from cxe.adapters.official_indices import OfficialIndexEngine  # noqa: E402
from cxe.application.emulator import (  # noqa: E402
    VARIABLES,
    EmulatorConfig,
    TrainingRun,
    assemble_emulator,
    choose_member_templates,
    emulate_mean_indices,
    fit_emulator,
)
from cxe.domain.analog import AnalogConfig  # noqa: E402
from cxe.domain.driver import bracket_gmst, exp_filter, fit_driver  # noqa: E402
from cxe.domain.errors import DataError  # noqa: E402
from cxe.domain.metric import score_indices  # noqa: E402
from cxe.domain.types import Array  # noqa: E402

SSP_STEMS = {"ssp126": "train_ssp126", "ssp370": "train_ssp370", "ssp585": "train_ssp585"}
HIST_STEM = "hist_train_1932_2014"
HIST_START = 1932


def sample_cells(per_region: int, seed: int) -> tuple[Array, Array, Array]:
    """Stratified sample of land cells: up to ``per_region`` cells per AR6 region.

    Args:
        per_region: Cells per region (all cells of smaller regions).
        seed: Sampling seed.

    Returns:
        ``(land_positions, regions, lat_deg)``: positions into the land-cell arrays, region code and latitude.
    """
    mask, lats = region_mask()
    flat = mask.ravel()
    land = np.flatnonzero(flat >= 0)
    regions = flat[land]
    lat_cell = np.repeat(lats, mask.shape[1])[land]
    rng = np.random.default_rng(seed)
    chosen = []
    for code in np.unique(regions):
        pos = np.flatnonzero(regions == code)
        chosen.append(np.sort(rng.choice(pos, size=min(per_region, pos.size), replace=False)))
    sel = np.concatenate(chosen)
    return sel, regions[sel], lat_cell[sel]


def main() -> None:
    """Run one validation fold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", required=True, choices=sorted(SSP_STEMS))
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--per-region", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--same-share", type=float, default=0.6)
    ap.add_argument("--same-decay", type=float, default=1.5)
    ap.add_argument("--no-std", action="store_true")
    ap.add_argument("--so2", action="store_true", help="add the filtered SO2 term to the pattern predictors")
    ap.add_argument("--tau-fast", type=float, default=8.0)
    ap.add_argument("--tau-slow", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", choices=["official", "fast"], default="fast")
    ap.add_argument("--train", nargs="*", help="training SSPs (default: the two not held out)")
    ap.add_argument(
        "--driver-all", action="store_true", help="DIAGNOSTIC ONLY: fit the driver on all runs incl. the held-out GMST"
    )
    ap.add_argument("--quad", action="store_true", help="add GMST squared to the pattern predictors")
    ap.add_argument("--fit-ssp-only", action="store_true", help="fit patterns on SSP years only")
    ap.add_argument(
        "--aer-region", default="", help="add the filtered AR6-region mean of this aerosol (e.g. SO2) per cell"
    )
    ap.add_argument("--aer-tau", type=float, default=8.0)
    ap.add_argument("--hist-early", action="store_true", help="add historical 1850-1931 to the fit and the pool")
    ap.add_argument(
        "--bracket", action="store_true", help="forced GMST of SSPs by interpolating the two bracketing training SSPs"
    )
    ap.add_argument(
        "--oracle-fit",
        action="store_true",
        help="DIAGNOSTIC ONLY: fit the patterns with the held-out run too; it stays out of the template pool",
    )
    ap.add_argument("--center", type=float, default=0.0, help="finite-pool centering fraction (0 = S2)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    t0 = time.time()

    store = LandStore()
    cells, regions, lat_deg = sample_cells(args.per_region, seed=12345)
    forcing = load_driver_inputs()
    hist_f = forcing["historical"]
    train_names = args.train if args.train else [n for n in SSP_STEMS if n != args.hold]

    def runs_for(names: list[str]) -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = [(hist_f.gmst, hist_f.erf, hist_f.so2, None, None)]
        for n in names:
            f = forcing[n]
            out.append((f.gmst, f.erf, f.so2, hist_f.erf, hist_f.so2))
        return out

    driver_names = list(SSP_STEMS) if args.driver_all else train_names
    driver = fit_driver(runs_for(driver_names), args.tau_fast, args.tau_slow)

    def driver_pred(name: str) -> Array:
        f = forcing[name]
        out: Array = driver.predict(f.erf, f.so2, hist_f.erf, hist_f.so2)
        return out

    def bracketed(name: str, g: Array) -> Array:
        """Bracket interpolation for the held-out SSP only; training SSPs keep the driver (so fits are unchanged)."""
        if name != args.hold:
            return g
        others = sorted(train_names, key=lambda n: float(driver_pred(n)[-20:].mean()))
        p_t = float(g[-20:].mean())
        lows = [n for n in others if float(driver_pred(n)[-20:].mean()) <= p_t]
        highs = [n for n in others if float(driver_pred(n)[-20:].mean()) > p_t]
        if not lows or not highs:
            return g
        lo, hi = lows[-1], highs[0]
        g_lo, g_hi = forcing[lo].gmst, forcing[hi].gmst
        if g_lo is None or g_hi is None:
            raise DataError(f"bracket: no simulated GMST for {lo} or {hi}")
        return bracket_gmst(g, driver_pred(lo), driver_pred(hi), g_lo, g_hi)

    def predictors(name: str) -> tuple[Array, Array]:
        f = forcing[name]
        hist = name != "historical"
        g = driver.predict(f.erf, f.so2, hist_f.erf if hist else None, hist_f.so2 if hist else None)
        if args.bracket and hist:
            g = bracketed(name, g)
        cols = [np.ones_like(g), g]
        if args.quad:
            cols.append((g - 287.0) ** 2)
        if args.so2:
            feats = driver.features(f.erf, f.so2, hist_f.erf if hist else None, hist_f.so2 if hist else None)
            cols.append(feats[:, 3])
        x = np.column_stack(cols)
        if args.aer_region:
            x = np.concatenate([np.repeat(x[:, None, :], len(cells), axis=1), regional_term(name)[:, :, None]], axis=2)
        return x, g

    aer_cache: dict[str, Array] = {}

    def regional_term(name: str) -> Array:
        """Filtered regional aerosol of each sampled cell's region, per year: (years, cells)."""
        if not aer_cache:
            h, codes = regional_annual("historical", args.aer_region)
            aer_cache["_scale"] = np.array(h.max())
            aer_cache["_col"] = np.searchsorted(codes, regions)
            aer_cache["historical"] = h / aer_cache["_scale"]
        if name not in aer_cache:
            aer_cache[name] = regional_annual(name, args.aer_region)[0] / aer_cache["_scale"]
        series = aer_cache[name]
        hist = aer_cache["historical"] if name != "historical" else None
        filt = np.column_stack(
            [
                exp_filter(series[:, j], args.aer_tau, None if hist is None else hist[:, j])
                for j in range(series.shape[1])
            ]
        )
        out: Array = filt[:, aer_cache["_col"]]
        return out

    def load(stem: str) -> dict[str, Array]:
        return {v: np.ascontiguousarray(store.daily(stem, v)[cells]) for v in VARIABLES}

    x_h, g_h = predictors("historical")
    offset = HIST_START - hist_f.start_year
    hist_fields = load(HIST_STEM)
    runs = [
        TrainingRun("historical", HIST_START, hist_fields, x_h[offset:], g_h[offset:], False, not args.fit_ssp_only)
    ]
    if args.hist_early:
        runs.append(
            TrainingRun("historical_early", 1850, load("hist_train_1850_1931"), x_h[:offset], g_h[:offset], False)
        )
    for n in train_names:
        x, g = predictors(n)
        runs.append(TrainingRun(n, 2015, load(SSP_STEMS[n]), x, g, True))
    print(f"loaded {len(cells)} cells, {len(runs)} runs in {time.time() - t0:.0f} s", flush=True)

    engine: OfficialIndexEngine | FastIndexEngine = (
        FastIndexEngine(hist_fields, HIST_START)
        if args.engine == "fast"
        else OfficialIndexEngine(hist_fields, HIST_START)
    )
    truth_path = ROOT / "runs" / "truth" / f"{args.hold}__s{args.per_region}.npz"
    if truth_path.exists():
        truth = dict(np.load(truth_path))
    else:
        truth_path.parent.mkdir(parents=True, exist_ok=True)
        truth = engine.compute(load(SSP_STEMS[args.hold]), 2015)
        np.savez(truth_path, **truth)
    print(f"truth ready {time.time() - t0:.0f} s", flush=True)

    config = EmulatorConfig(
        AnalogConfig(args.members, args.scale, args.same_share, args.same_decay),
        not args.no_std,
        args.seed,
        args.center,
    )
    x_t, g_t = predictors(args.hold)
    if args.oracle_fit:
        held = TrainingRun(args.hold, 2015, load(SSP_STEMS[args.hold]), x_t, g_t, True)
        both = fit_emulator([*runs, held], config)
        fitted = assemble_emulator(runs, both.mean, both.log_std)
    else:
        fitted = fit_emulator(runs, config)
    n_days = store.daily(SSP_STEMS[args.hold], "tas").shape[1]
    templates = choose_member_templates(fitted, config, g_t, 2015)
    pred = emulate_mean_indices(
        fitted,
        templates,
        x_t,
        2015,
        n_days,
        engine,
        lambda k: print(f"member {k} {time.time() - t0:.0f} s", flush=True),
        center=config.center,
    )
    scores = score_indices(truth, pred, regions, lat_deg)
    out = {"args": vars(args), "cells": len(cells), "seconds": round(time.time() - t0), "scores": scores}
    path = ROOT / "runs" / "validate" / f"{args.tag}__{args.hold}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    np.savez(path.with_suffix(".npz"), **pred)
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
