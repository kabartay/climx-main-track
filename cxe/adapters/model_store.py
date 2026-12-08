"""Save and load the fitted parameters of a packaged run (the "weights" of the reproducibility package).

A model directory holds:

- ``model.json``: settings, driver timescales and coefficients, cell count, pattern names, format version;
- ``patterns.npz``: per-cell monthly pattern coefficients, ``mean__<var>`` and ``log_std__<var>``, each
  (n_predictors, cells, 12) float64;
- ``templates.npz``: the template draws (years, members) and the pool they index (run number and year of each pool
  entry, and its forced GMST), so inference can check that its pool is the one the draws were made on.

The template pool itself is the ClimX training data, which the package does not redistribute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxe.domain.driver import DriverModel
from cxe.domain.errors import DataError
from cxe.domain.pattern import MonthlyPattern
from cxe.domain.types import Array

FORMAT = 1


@dataclass(frozen=True)
class SavedModel:
    """Fitted parameters of a packaged run.

    Attributes:
        settings: Run settings (``cxe.interfaces.pipeline.Settings.to_dict``).
        driver: Fitted GMST driver.
        mean: Variable to mean pattern on all land cells (log mean for pr).
        log_std: Temperature variable to log-std pattern on all land cells.
        templates: Array (years, members) of pool indices.
        pool_run: Run number of each pool entry.
        pool_year: Year (from the run's start) of each pool entry.
        pool_gmst: Forced GMST of each pool entry.
    """

    settings: dict[str, Any]
    driver: DriverModel
    mean: dict[str, MonthlyPattern]
    log_std: dict[str, MonthlyPattern]
    templates: Array
    pool_run: Array
    pool_year: Array
    pool_gmst: Array

    def patterns_for(self, first: int, stop: int) -> tuple[dict[str, MonthlyPattern], dict[str, MonthlyPattern]]:
        """Mean and log-std patterns restricted to land cells ``first:stop``.

        Args:
            first: First land cell.
            stop: One past the last land cell.

        Returns:
            The two pattern dictionaries.
        """
        mean = {v: MonthlyPattern(np.ascontiguousarray(p.coef[:, first:stop])) for v, p in self.mean.items()}
        log_std = {v: MonthlyPattern(np.ascontiguousarray(p.coef[:, first:stop])) for v, p in self.log_std.items()}
        return mean, log_std


def save_model(path: Path, model: SavedModel) -> None:
    """Write a model directory.

    Args:
        path: Directory (created).
        model: Fitted parameters.
    """
    path.mkdir(parents=True, exist_ok=True)
    arrays = {f"mean__{v}": p.coef for v, p in model.mean.items()}
    arrays.update({f"log_std__{v}": p.coef for v, p in model.log_std.items()})
    np.savez(path / "patterns.npz", **arrays)
    np.savez(
        path / "templates.npz",
        templates=model.templates,
        pool_run=model.pool_run,
        pool_year=model.pool_year,
        pool_gmst=model.pool_gmst,
    )
    cells = next(iter(model.mean.values())).coef.shape[1]
    meta = {
        "format": FORMAT,
        "settings": model.settings,
        "driver": {
            "tau_fast": model.driver.tau_fast,
            "tau_slow": model.driver.tau_slow,
            "coef": [float(c) for c in model.driver.coef],
        },
        "cells": int(cells),
        "patterns": sorted(arrays),
    }
    (path / "model.json").write_text(json.dumps(meta, indent=1) + "\n")


def load_model(path: Path) -> SavedModel:
    """Read a model directory.

    Args:
        path: Directory written by ``save_model``.

    Returns:
        The fitted parameters.

    Raises:
        DataError: If a file is missing or the format version is unknown.
    """
    meta_path = path / "model.json"
    if not meta_path.exists():
        raise DataError(f"load_model: {meta_path} not found (run scripts/train.py first)")
    meta = json.loads(meta_path.read_text())
    if meta.get("format") != FORMAT:
        raise DataError(f"load_model: {meta_path} has format {meta.get('format')}, expected {FORMAT}")
    with np.load(path / "patterns.npz") as z:
        mean = {k.split("__", 1)[1]: MonthlyPattern(z[k]) for k in z.files if k.startswith("mean__")}
        log_std = {k.split("__", 1)[1]: MonthlyPattern(z[k]) for k in z.files if k.startswith("log_std__")}
    with np.load(path / "templates.npz") as z:
        t = {k: z[k] for k in z.files}
    d = meta["driver"]
    driver = DriverModel(float(d["tau_fast"]), float(d["tau_slow"]), np.array(d["coef"], dtype=np.float64))
    return SavedModel(
        meta["settings"], driver, mean, log_std, t["templates"], t["pool_run"], t["pool_year"], t["pool_gmst"]
    )
