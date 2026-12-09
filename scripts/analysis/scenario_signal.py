"""How much of a scenario's score is set by its forced signal, and what that implies for SSP2-4.5.

For one index and cell, R^2 = 1 - MSE / Var_t(truth). If the truth is a forced response plus internal noise, then
Var_t(truth) is about S + N, where S is the variance of the forced response and N the variance of the noise. An
emulator that predicts the forced response exactly has MSE = N, so its R^2 is S / (S + N): the "signal-limited"
score. A scenario with less warming has a smaller S and a lower attainable score, however good the emulator is.

Per fold, S is the temporal variance of the emulator's member-mean prediction, N the variance of the truth around a
cubic in time (ddof 4) and the systematic error E = MSE - N. For SSP2-4.5 there is no truth: S comes from the
submitted S2 file at the same 368 validation cells and N from the mean of the three folds. Two projections:

- "signal-limited": R^2 = S / (S + N), every fold and SSP2-4.5.
- "bracket error": R^2 = 1 - (N + E) / (S + N) with E the mean of the SSP1-2.6 and SSP3-7.0 folds, which bracket
  SSP2-4.5 in forcing.

Scores aggregate as the official metric (per-cell nNSE = R^2 / (2 - R^2), area-weighted region means, then the mean
over regions and indices) on the 368 stratified cells, not the full grid.

Usage: .venv/bin/python scripts/analysis/scenario_signal.py <validate tag> <submission parquet>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from validate import sample_cells  # noqa: E402

from cxe.adapters.official import region_mask  # noqa: E402
from cxe.domain.metric import nnse_cells, region_score  # noqa: E402
from cxe.domain.types import Array  # noqa: E402

FOLDS = ("ssp126", "ssp370", "ssp585")
YEARS = 86
EPS = 1e-12


def noise_var(truth: Array) -> Array:
    """Variance of each column around a cubic in time.

    Args:
        truth: Array (years, cells).

    Returns:
        Residual variance per cell (ddof 4).
    """
    t = np.linspace(-1.0, 1.0, truth.shape[0])
    basis = np.vander(t, 4)
    coef, *_ = np.linalg.lstsq(basis, truth, rcond=None)
    resid = truth - basis @ coef
    return np.asarray(np.sum(resid**2, axis=0) / (truth.shape[0] - 4))


def score_from_r2(r2: Array, regions: Array, lat: Array) -> float:
    """Official aggregation of per-cell R^2.

    Args:
        r2: R^2 per cell (NaN where the cell is not scored).
        regions: AR6 region code per cell.
        lat: Latitude per cell in degrees.

    Returns:
        Region-wise nNSE for one index.
    """
    return float(region_score(r2 / (2.0 - r2), regions, lat))


def ssp245_prediction(path: Path, flat: Array, names: list[str]) -> dict[str, Array]:
    """S2's SSP2-4.5 index values at the validation cells.

    Args:
        path: Submission parquet (rows: year, then latitude, then longitude).
        flat: Flat grid positions of the cells.
        names: Index names.

    Returns:
        Index name to array (years, cells).
    """
    n_grid = 192 * 288
    rows = (np.arange(YEARS)[:, None] * n_grid + flat[None, :]).ravel()
    table = pq.read_table(path, columns=names).take(rows)
    return {k: table.column(k).to_numpy().reshape(YEARS, flat.size) for k in names}


def main() -> None:
    """Print actual, signal-limited and projected scores per index."""
    tag, sub = sys.argv[1], Path(sys.argv[2])
    sel, regions, lat = sample_cells(8, seed=12345)
    mask, _ = region_mask()
    flat = np.flatnonzero(mask.ravel() >= 0)[sel]

    truth = {f: np.load(ROOT / "runs" / "truth" / f"{f}__s8.npz") for f in FOLDS}
    pred = {f: np.load(ROOT / "runs" / "validate" / f"{tag}__{f}.npz") for f in FOLDS}
    names = list(truth[FOLDS[0]].files)
    p245 = ssp245_prediction(sub, flat, names)

    cols = ["actual", "siglim"]
    table: dict[str, dict[str, float]] = {}
    for name in names:
        row: dict[str, float] = {}
        noise, err = {}, {}
        for f in FOLDS:
            t = truth[f][name].astype(np.float64)
            p = pred[f][name].astype(np.float64)
            ok = t.var(axis=0) > 1e-6
            s, n = p.var(axis=0), noise_var(t)
            mse = np.mean((t - p) ** 2, axis=0)
            noise[f], err[f] = n, mse - n
            r2 = np.where(ok & (s + n > EPS), s / np.maximum(s + n, EPS), np.nan)
            row[f"{f} actual"] = float(region_score(nnse_cells(t, p), regions, lat))
            row[f"{f} siglim"] = score_from_r2(r2, regions, lat)
        s = p245[name].astype(np.float64).var(axis=0)
        n = np.mean([noise[f] for f in FOLDS], axis=0)
        e = 0.5 * (err["ssp126"] + err["ssp370"])
        ok = (s + n) > 1e-6
        row["ssp245 siglim"] = score_from_r2(np.where(ok, s / np.maximum(s + n, EPS), np.nan), regions, lat)
        r2_bracket = np.where(ok, 1.0 - (n + e) / np.maximum(s + n, EPS), np.nan)
        row["ssp245 bracket"] = score_from_r2(r2_bracket, regions, lat)
        row["S ratio 245/370"] = float(np.median(s / np.maximum(pred["ssp370"][name].var(axis=0), EPS)))
        table[name] = row

    keys = [f"{f} {c}" for f in FOLDS for c in cols] + ["ssp245 siglim", "ssp245 bracket", "S ratio 245/370"]
    print("index   " + " ".join(f"{k:>15s}" for k in keys))
    for name, row in table.items():
        print(f"{name:7s} " + " ".join(f"{row[k]:15.4f}" for k in keys))
    print("mean    " + " ".join(f"{np.nanmean([r[k] for r in table.values()]):15.4f}" for k in keys))


if __name__ == "__main__":
    main()
