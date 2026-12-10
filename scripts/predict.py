"""Emulate SSP2-4.5 on all land cells from a saved model and write a submission.

Usage::

    .venv/bin/python scripts/predict.py --model s2 [--part k/n] [--engine fast|official] [--save-daily K]

Loads ``models/<model>/`` (``scripts/train.py``), rebuilds each chunk's emulator from the saved patterns and the
training daily fields (the template pool), and averages the 15 indices over the saved template draws. The draws are
the same for every chunk, so one realization is one complete set of daily fields. Per-chunk index means go to
``runs/predict/<tag>/`` (resumable; run several ``--part`` processes in parallel); when every chunk exists the
submission is assembled into ``submissions/<tag>.parquet``. ``--save-daily K`` also writes the daily fields of the
first K realizations to ``<daily-dir>/member_<k>/cells_<first cell>.nc`` (``cxe.adapters.daily_writer``; about
15 GB per realization).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cxe.adapters.daily_writer import write_daily_chunk  # noqa: E402
from cxe.adapters.fast_engine import FastIndexEngine  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.adapters.model_store import load_model  # noqa: E402
from cxe.adapters.official import INDEX_COLUMNS, land_flat_index  # noqa: E402
from cxe.adapters.official_indices import OfficialIndexEngine  # noqa: E402
from cxe.adapters.submission import build_submission  # noqa: E402
from cxe.application.emulator import IndexEngine, assemble_emulator, emulate_mean_indices  # noqa: E402
from cxe.domain.errors import DataError  # noqa: E402
from cxe.domain.types import Array  # noqa: E402
from cxe.interfaces.pipeline import (  # noqa: E402
    HIST_START,
    HIST_STEM,
    TARGET,
    TARGET_DAYS,
    TARGET_START,
    Settings,
    chunks,
    scenario_predictors,
    training_runs,
)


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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="model name under models/ (scripts/train.py --tag)")
    ap.add_argument("--tag", help="output name (default: the model name)")
    ap.add_argument("--engine", choices=["official", "fast"], default="fast")
    ap.add_argument("--part", default="0/1", help="k/n: this process handles chunks with index %% n == k")
    ap.add_argument("--save-daily", type=int, default=0, help="write the daily fields of the first K realizations")
    ap.add_argument("--daily-dir", type=Path, help="where daily fields go (default runs/daily/<tag>)")
    args = ap.parse_args()
    t0 = time.time()
    tag = args.tag or args.model
    model = load_model(ROOT / "models" / args.model)
    settings = Settings(**model.settings)
    out_dir = ROOT / "runs" / "predict" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"args_{args.part.replace('/', 'of')}.json").write_text(
        json.dumps({**vars(args), "daily_dir": str(args.daily_dir), "settings": model.settings}, indent=1)
    )
    daily_dir = args.daily_dir or ROOT / "runs" / "daily" / tag

    store = LandStore()
    forcing = load_driver_inputs()
    x_t, _ = scenario_predictors(model.driver, forcing, TARGET, settings)
    flat = land_flat_index()
    lat_grid = store.array(HIST_STEM, "lat")
    lon_grid = store.array(HIST_STEM, "lon")
    part_k, part_n = (int(v) for v in args.part.split("/"))
    all_chunks = chunks(flat.size, settings.chunk)
    for ci, (c0, c1) in enumerate(all_chunks):
        path = out_dir / f"chunk_{c0:05d}.npz"
        if ci % part_n != part_k or path.exists():
            continue
        runs = training_runs(store, model.driver, forcing, settings, c0, c1)
        fitted = assemble_emulator(runs, *model.patterns_for(c0, c1))
        if not (
            np.array_equal(fitted.pool_run, model.pool_run)
            and np.array_equal(fitted.pool_year, model.pool_year)
            # Float rounding differs across platforms (5.7e-14 K, Mac-trained model on Linux); the draws are loaded.
            and np.allclose(fitted.pool_gmst(), model.pool_gmst, rtol=0.0, atol=1e-9)
        ):
            raise DataError(f"predict: template pool of cells {c0}-{c1} differs from the one saved in the model")
        cell_index = flat[c0:c1]
        lat = lat_grid[cell_index // lon_grid.size]
        lon = lon_grid[cell_index % lon_grid.size]

        def sink(
            k: int, fields: dict[str, Array], a: int = c0, ci_: Array = cell_index, la: Array = lat, lo: Array = lon
        ) -> None:
            if k < args.save_daily:
                write_daily_chunk(
                    daily_dir / f"member_{k:03d}" / f"cells_{a:05d}.nc", fields, la, lo, ci_, TARGET_START
                )

        pred = emulate_mean_indices(
            fitted,
            model.templates,
            x_t,
            TARGET_START,
            TARGET_DAYS,
            make_engine(args.engine, runs[0].fields),
            fields_sink=sink if args.save_daily else None,
            center=settings.center,
        )
        np.savez(path, **pred)
        print(f"cells {c0}-{c1} done at {time.time() - t0:.0f} s", flush=True)

    paths = sorted(out_dir.glob("chunk_*.npz"))
    if len(paths) < len(all_chunks):
        print(f"{len(paths)} of {len(all_chunks)} chunks present; assemble after all parts finish")
        return
    parts = [dict(np.load(p)) for p in paths]
    land_pred = {name: np.concatenate([p[name] for p in parts], axis=1) for name in INDEX_COLUMNS}
    frame = build_submission(land_pred)
    sub = ROOT / "submissions" / f"{tag}.parquet"
    sub.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(sub, index=False)
    print(f"wrote {sub} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
