"""Finite-pool centering of the analog emulator (OpenSpec change pool-centering), on synthetic fields."""

import numpy as np

from cxe.application.emulator import (
    VARIABLES,
    EmulatorConfig,
    FittedEmulator,
    TrainingRun,
    _monthly_means,
    analog_member_mask,
    choose_member_templates,
    emulate_mean_indices,
    fit_emulator,
    pool_departures,
)
from cxe.domain.analog import AnalogConfig
from cxe.domain.types import Array

CELLS = 3
YEARS = 12


class _NullEngine:
    """Index engine stub: one constant index, so only the daily fields matter."""

    def compute(self, fields: dict[str, Array], start_year: int) -> dict[str, Array]:
        return {"X": np.zeros((1, CELLS))}


def _setup(center: float) -> tuple[FittedEmulator, EmulatorConfig, Array, Array]:
    rng = np.random.default_rng(3)
    g = np.linspace(0.0, 1.5, YEARS)
    x = np.column_stack([np.ones(YEARS), g])
    fields = {v: (280 + 2 * np.repeat(g, 365)[None, :] + rng.normal(0, 3, (CELLS, YEARS * 365))) for v in VARIABLES}
    fields["pr"] = rng.gamma(0.5, 6.0, (CELLS, YEARS * 365))
    runs = [TrainingRun("ssp", 2015, {k: v.astype(np.float32) for k, v in fields.items()}, x, g, True)]
    config = EmulatorConfig(AnalogConfig(16, 0.3, 0.0, 1.0), True, 0, center)
    fitted = fit_emulator(runs, config)
    target = np.column_stack([np.ones(4), np.array([0.5, 0.7, 0.9, 1.1])])
    templates = choose_member_templates(fitted, config, target[:, 1], 2040)
    return fitted, config, target, templates


def _fields(center: float) -> list[dict[str, Array]]:
    fitted, _, target, templates = _setup(center)
    out: list[dict[str, Array]] = []
    emulate_mean_indices(
        fitted, templates, target, 2040, 4 * 365, _NullEngine(), fields_sink=lambda k, f: out.append(f), center=center
    )
    return out


def test_center_zero_is_unchanged() -> None:
    fitted, _, target, templates = _setup(0.0)
    base: list[dict[str, Array]] = []
    sink = base.append
    emulate_mean_indices(fitted, templates, target, 2040, 4 * 365, _NullEngine(), fields_sink=lambda k, f: sink(f))
    for a, b in zip(base, _fields(0.0), strict=True):
        for v in VARIABLES:
            np.testing.assert_array_equal(a[v], b[v])


def test_center_one_removes_most_of_the_departure() -> None:
    fitted, _, target, templates = _setup(1.0)
    analog = analog_member_mask(fitted, templates, 2040)
    assert analog.all()  # same-year share 0
    before = pool_departures(fitted, templates, analog, target, 4 * 365)
    members = _fields(1.0)
    for v in VARIABLES:
        after = np.zeros_like(before[v])
        for i in range(4):
            forced = _monthly_means(fitted.forced_daily(v, target[i], 365))
            for m in members:
                mm = _monthly_means(m[v][:, i * 365 : (i + 1) * 365])
                after[i] += (np.log(mm / forced) if v == "pr" else mm - forced) / len(members)
        # Temperatures: removed exactly; rain: up to the log of a mean versus the mean of logs.
        assert np.abs(after).mean() < (0.1 if v == "pr" else 1e-4) * np.abs(before[v]).mean()
