"""Emulate SSP2-4.5 on all land cells and write a submission.

Usage::

    .venv/bin/python scripts/predict.py --members 50 --tag v1 [--engine official|fast] [--chunk 1500]

Same emulator and settings as ``scripts/validate.py``, fitted on the historical run and all three training SSPs.
Cells are processed in chunks; the template years depend only on the pool and the seed, so every chunk uses the
same draws (one realization = one complete set of daily fields). Per-chunk index means are saved under
``runs/predict/<tag>/`` (resumable), then assembled into ``submissions/<tag>.parquet``.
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

from cxe.adapters.fast_engine import FastIndexEngine  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import TRAINING_SSPS, load_driver_inputs  # noqa: E402
from cxe.adapters.official import INDEX_COLUMNS, land_flat_index  # noqa: E402
from cxe.adapters.official_indices import OfficialIndexEngine  # noqa: E402
from cxe.adapters.submission import build_submission  # noqa: E402
from cxe.application.emulator import (  # noqa: E402
    VARIABLES,
    EmulatorConfig,
    IndexEngine,
    TrainingRun,
    emulate_mean_indices,
    fit_emulator,
)
from cxe.domain.analog import AnalogConfig  # noqa: E402
from cxe.domain.driver import fit_driver  # noqa: E402
from cxe.domain.types import Array  # noqa: E402

HIST_STEM = "hist_train_1932_2014"
HIST_START = 1932
TARGET_DAYS = 31389


def make_engine(kind: str, hist_fields: dict[str, Array]) -> IndexEngine:
    """Index engine for one chunk.

    Args:
        kind: ``official`` (hosts' xclim code) or ``fast`` (exact re-implementation, ``cxe.indices``).
        hist_fields: Historical fields of the chunk's cells (percentile base 1961-1990).

    Returns:
        The engine.
    """
    if kind == "official":
        return OfficialIndexEngine(hist_fields, HIST_START)
    return FastIndexEngine(hist_fields, HIST_START)


def main() -> None:
    """Run the prediction."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=50)
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--same-share", type=float, default=0.6)
    ap.add_argument("--same-decay", type=float, default=1.5)
    ap.add_argument("--no-std", action="store_true")
    ap.add_argument("--so2", action="store_true")
    ap.add_argument("--tau-fast", type=float, default=8.0)
    ap.add_argument("--tau-slow", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--engine", choices=["official", "fast"], default="fast")
    ap.add_argument("--part", default="0/1", help="k/n: this process handles chunks with index % n == k")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out_dir = ROOT / "runs" / "predict" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"args_{args.part.replace('/', 'of')}.json").write_text(json.dumps(vars(args), indent=1))

    store = LandStore()
    forcing = load_driver_inputs()
    hist_f = forcing["historical"]
    runs_in: list[tuple[Any, ...]] = [(hist_f.gmst, hist_f.erf, hist_f.so2, None, None)]
    runs_in += [(forcing[n].gmst, forcing[n].erf, forcing[n].so2, hist_f.erf, hist_f.so2) for n in TRAINING_SSPS]
    driver = fit_driver(runs_in, args.tau_fast, args.tau_slow)

    def predictors(name: str) -> tuple[Array, Array]:
        f = forcing[name]
        hist = name != "historical"
        eh, sh = (hist_f.erf, hist_f.so2) if hist else (None, None)
        g = driver.predict(f.erf, f.so2, eh, sh)
        cols = [np.ones_like(g), g]
        if args.so2:
            cols.append(driver.features(f.erf, f.so2, eh, sh)[:, 3])
        return np.column_stack(cols), g

    config = EmulatorConfig(
        AnalogConfig(args.members, args.scale, args.same_share, args.same_decay), not args.no_std, args.seed
    )
    x_h, g_h = predictors("historical")
    offset = HIST_START - hist_f.start_year
    ssp_pred = {n: predictors(n) for n in TRAINING_SSPS}
    x_t, g_t = predictors("ssp245")
    n_cells = land_flat_index().size
    part_k, part_n = (int(v) for v in args.part.split("/"))
    for ci, c0 in enumerate(range(0, n_cells, args.chunk)):
        if ci % part_n != part_k:
            continue
        c1 = min(n_cells, c0 + args.chunk)
        path = out_dir / f"chunk_{c0:05d}.npz"
        if path.exists():
            continue

        def load(stem: str, a: int = c0, b: int = c1) -> dict[str, Array]:
            return {v: np.ascontiguousarray(store.daily(stem, v)[a:b]) for v in VARIABLES}

        hist_fields = load(HIST_STEM)
        runs = [TrainingRun("historical", HIST_START, hist_fields, x_h[offset:], g_h[offset:], False)]
        runs += [TrainingRun(n, 2015, load(f"train_{n}"), *ssp_pred[n], True) for n in TRAINING_SSPS]
        fitted = fit_emulator(runs, config)
        pred = emulate_mean_indices(fitted, config, x_t, g_t, 2015, TARGET_DAYS, make_engine(args.engine, hist_fields))
        np.savez(path, **pred)
        print(f"cells {c0}-{c1} done at {time.time() - t0:.0f} s", flush=True)

    expected = len(range(0, n_cells, args.chunk))
    paths = sorted(out_dir.glob("chunk_*.npz"))
    if len(paths) < expected:
        print(f"{len(paths)} of {expected} chunks present; assemble after all parts finish")
        return
    parts = [dict(np.load(p)) for p in paths]
    land_pred = {name: np.concatenate([p[name] for p in parts], axis=1) for name in INDEX_COLUMNS}
    frame = build_submission(land_pred)
    sub = ROOT / "submissions" / f"{args.tag}.parquet"
    sub.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(sub, index=False)
    print(f"wrote {sub} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
