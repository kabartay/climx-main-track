"""Training and inference pipeline shared by ``scripts/train.py`` and ``scripts/predict.py``.

Training fits the driver on the historical run and the three training SSPs, the per-cell monthly patterns chunk by
chunk over the 27,871 land cells, and the template draws (seeded); ``cxe.adapters.model_store`` saves them.
Inference loads them, rebuilds each chunk's emulator from the saved patterns and the training daily fields (the
template pool), and computes the mean indices of the target scenario.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from cxe.adapters.land_store import LandStore
from cxe.adapters.lite import TRAINING_SSPS, RunForcing
from cxe.application.emulator import VARIABLES, EmulatorConfig, TrainingRun
from cxe.domain.analog import AnalogConfig
from cxe.domain.driver import DriverModel, fit_driver
from cxe.domain.errors import DataError
from cxe.domain.types import Array

HIST_STEM = "hist_train_1932_2014"
HIST_START = 1932
TARGET = "ssp245"
TARGET_START = 2015
TARGET_DAYS = 31389


@dataclass(frozen=True)
class Settings:
    """Every setting of a packaged run (all fixed before training; see ``REPRODUCE.md`` for how they were chosen).

    Attributes:
        members: Realizations averaged per index.
        scale: Analog GMST distance scale (K).
        same_share: Share of members drawn from the same calendar year of a training SSP in the first years.
        same_decay: e-folding of that share (years).
        std_scaling: Rescale temperature anomalies by the forced change of the monthly standard deviation.
        so2: Add the filtered global SO2 term to the pattern predictors.
        tau_fast: Fast driver timescale (years).
        tau_slow: Slow driver timescale (years).
        seed: Seed of the template draws.
        chunk: Cells per chunk (the patterns are fitted per chunk; the result does not depend on it beyond float
            rounding, but the packaged run uses this value).
        center: Finite-pool centering fraction (0 = none; OpenSpec change pool-centering).
    """

    members: int = 256
    scale: float = 0.6
    same_share: float = 0.6
    same_decay: float = 1.5
    std_scaling: bool = True
    so2: bool = False
    tau_fast: float = 8.0
    tau_slow: float = 200.0
    seed: int = 0
    chunk: int = 1000
    center: float = 0.0

    def emulator_config(self) -> EmulatorConfig:
        """Emulator settings."""
        return EmulatorConfig(
            AnalogConfig(self.members, self.scale, self.same_share, self.same_decay),
            self.std_scaling,
            self.seed,
            self.center,
        )

    def to_dict(self) -> dict[str, object]:
        """Plain dictionary for JSON."""
        return asdict(self)


def fit_global_driver(forcing: dict[str, RunForcing], settings: Settings) -> DriverModel:
    """Fit the GMST driver on the historical run and the three training SSPs.

    Args:
        forcing: Driver inputs per run (``cxe.adapters.lite.load_driver_inputs``).
        settings: Run settings.

    Returns:
        The fitted driver.

    Raises:
        DataError: If a training run has no GMST.
    """
    hist = forcing["historical"]
    runs: list[tuple[Array, Array, Array, Array | None, Array | None]] = []
    for name in ("historical", *TRAINING_SSPS):
        f = forcing[name]
        if f.gmst is None:
            raise DataError(f"fit_global_driver: run {name} has no GMST")
        h = name != "historical"
        runs.append((f.gmst, f.erf, f.so2, hist.erf if h else None, hist.so2 if h else None))
    return fit_driver(runs, settings.tau_fast, settings.tau_slow)


def scenario_predictors(
    driver: DriverModel, forcing: dict[str, RunForcing], name: str, settings: Settings
) -> tuple[Array, Array]:
    """Pattern predictors and forced GMST of one run.

    Args:
        driver: Fitted driver.
        forcing: Driver inputs per run.
        name: Run name (``historical``, a training SSP or ``ssp245``).
        settings: Run settings.

    Returns:
        Predictors (years, n_predictors) with an intercept column first, and the forced GMST per year. The
        historical run starts at its first forcing year (1850).
    """
    f = forcing[name]
    hist = forcing["historical"]
    eh, sh = (hist.erf, hist.so2) if name != "historical" else (None, None)
    g = driver.predict(f.erf, f.so2, eh, sh)
    cols = [np.ones_like(g), g]
    if settings.so2:
        cols.append(driver.features(f.erf, f.so2, eh, sh)[:, 3])
    return np.column_stack(cols), g


def training_runs(
    store: LandStore,
    driver: DriverModel,
    forcing: dict[str, RunForcing],
    settings: Settings,
    first: int,
    stop: int,
) -> list[TrainingRun]:
    """Training runs (template pool and fit data) on land cells ``first:stop``.

    Args:
        store: Extracted land fields.
        driver: Fitted driver.
        forcing: Driver inputs per run.
        settings: Run settings.
        first: First land cell.
        stop: One past the last land cell.

    Returns:
        The historical run (1932-2014) and the three training SSPs.
    """

    def load(stem: str) -> dict[str, Array]:
        return {v: np.ascontiguousarray(store.daily(stem, v)[first:stop]) for v in VARIABLES}

    x_h, g_h = scenario_predictors(driver, forcing, "historical", settings)
    offset = HIST_START - forcing["historical"].start_year
    runs = [TrainingRun("historical", HIST_START, load(HIST_STEM), x_h[offset:], g_h[offset:], False)]
    for name in TRAINING_SSPS:
        x, g = scenario_predictors(driver, forcing, name, settings)
        runs.append(TrainingRun(name, TARGET_START, load(f"train_{name}"), x, g, True))
    return runs


def chunks(n_cells: int, size: int) -> list[tuple[int, int]]:
    """Cell ranges ``[first, stop)`` of the chunks.

    Args:
        n_cells: Number of land cells.
        size: Cells per chunk.

    Returns:
        The ranges in order.
    """
    return [(c0, min(n_cells, c0 + size)) for c0 in range(0, n_cells, size)]
