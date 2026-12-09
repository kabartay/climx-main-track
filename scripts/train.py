"""Fit the packaged emulator on all land cells and save its parameters.

Usage::

    .venv/bin/python scripts/train.py --tag s2 [--members 256 --scale 0.6 ... --seed 0]

Fits the GMST driver on the historical run and the three training SSPs, the per-cell monthly patterns chunk by chunk
over the 27,871 land cells, and draws the template years of every target year and realization (seeded). Writes
``models/<tag>/`` (``cxe.adapters.model_store``). The defaults are the settings of submission S2.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.adapters.model_store import SavedModel, save_model  # noqa: E402
from cxe.adapters.official import land_flat_index  # noqa: E402
from cxe.application.emulator import choose_member_templates, fit_emulator  # noqa: E402
from cxe.domain.errors import DataError  # noqa: E402
from cxe.domain.pattern import MonthlyPattern  # noqa: E402
from cxe.domain.types import Array  # noqa: E402
from cxe.interfaces.pipeline import (  # noqa: E402
    TARGET,
    TARGET_START,
    Settings,
    chunks,
    fit_global_driver,
    scenario_predictors,
    training_runs,
)


def parse_settings(argv: list[str] | None = None) -> tuple[str, Settings]:
    """Command-line tag and settings (defaults from ``Settings``).

    Args:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        The model tag and the settings.
    """
    d = Settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="model name; writes models/<tag>/")
    ap.add_argument("--members", type=int, default=d.members)
    ap.add_argument("--scale", type=float, default=d.scale)
    ap.add_argument("--same-share", type=float, default=d.same_share)
    ap.add_argument("--same-decay", type=float, default=d.same_decay)
    ap.add_argument("--no-std", action="store_true", help="no standard-deviation rescaling of temperatures")
    ap.add_argument("--so2", action="store_true", help="add the filtered global SO2 term to the patterns")
    ap.add_argument("--tau-fast", type=float, default=d.tau_fast)
    ap.add_argument("--tau-slow", type=float, default=d.tau_slow)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--chunk", type=int, default=d.chunk)
    ap.add_argument("--center", type=float, default=d.center, help="finite-pool centering fraction")
    a = ap.parse_args(argv)
    settings = Settings(
        a.members,
        a.scale,
        a.same_share,
        a.same_decay,
        not a.no_std,
        a.so2,
        a.tau_fast,
        a.tau_slow,
        a.seed,
        a.chunk,
        a.center,
    )
    return a.tag, settings


def main() -> None:
    """Fit and save."""
    tag, settings = parse_settings()
    t0 = time.time()
    store = LandStore()
    forcing = load_driver_inputs()
    driver = fit_global_driver(forcing, settings)
    _, g_t = scenario_predictors(driver, forcing, TARGET, settings)
    config = settings.emulator_config()
    n_cells = land_flat_index().size
    mean: dict[str, list[Array]] = {}
    log_std: dict[str, list[Array]] = {}
    templates: Array | None = None
    pool: tuple[Array, Array, Array] | None = None
    for c0, c1 in chunks(n_cells, settings.chunk):
        fitted = fit_emulator(training_runs(store, driver, forcing, settings, c0, c1), config)
        if templates is None:
            templates = choose_member_templates(fitted, config, g_t, TARGET_START)
            pool = (fitted.pool_run, fitted.pool_year, fitted.pool_gmst())
        for v, p in fitted.mean.items():
            mean.setdefault(v, []).append(p.coef)
        for v, p in fitted.log_std.items():
            log_std.setdefault(v, []).append(p.coef)
        print(f"cells {c0}-{c1} fitted at {time.time() - t0:.0f} s", flush=True)
    if templates is None or pool is None:
        raise DataError("train: no land cells")
    model = SavedModel(
        settings.to_dict(),
        driver,
        {v: MonthlyPattern(np.concatenate(c, axis=1)) for v, c in mean.items()},
        {v: MonthlyPattern(np.concatenate(c, axis=1)) for v, c in log_std.items()},
        templates,
        *pool,
    )
    out = ROOT / "models" / tag
    save_model(out, model)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
