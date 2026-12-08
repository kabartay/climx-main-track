"""Out-of-sample index-level reference: per-cell linear fits of each index on the other two SSPs, scored on the third.

Not a submittable model (the rules require indices from daily fields). It shows how much of each index a smooth
forced signal can explain when the fit never sees the held-out scenario, which the in-sample ceiling overstates.

Usage::

    .venv/bin/python scripts/analysis/ceiling_oos.py --hold ssp370

Needs ``runs/truth/<ssp>__s8.npz`` for all three SSPs (written by ``scripts/validate.py``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.domain.driver import fit_driver  # noqa: E402
from cxe.domain.metric import score_indices  # noqa: E402
from cxe.domain.types import Array  # noqa: E402
from scripts.validate import SSP_STEMS, sample_cells  # noqa: E402


def smooth(series: Array, half: int = 5) -> Array:
    """Centred running mean with edge padding.

    Args:
        series: Annual series.
        half: Half window in years.

    Returns:
        Smoothed series of the same length.
    """
    out: Array = np.convolve(np.pad(series, half, mode="edge"), np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
    return out


def design(g: Array) -> Array:
    """Predictors per year: intercept, GMST and a dummy for the partial year 2100.

    Args:
        g: GMST per year from 2015 (K).

    Returns:
        Array (years, 3).
    """
    last = (np.arange(g.size) == g.size - 1).astype(float)
    return np.column_stack([np.ones(g.size), g, last])


def main() -> None:
    """Score the out-of-sample index-level fits for one held-out SSP."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", required=True, choices=sorted(SSP_STEMS))
    args = ap.parse_args()
    _, regions, lat = sample_cells(8, seed=12345)
    forcing = load_driver_inputs()
    hist = forcing["historical"]
    train = [n for n in SSP_STEMS if n != args.hold]
    truth = {n: dict(np.load(ROOT / "runs" / "truth" / f"{n}__s8.npz")) for n in SSP_STEMS}
    runs = [(hist.gmst, hist.erf, hist.so2, None, None)]
    runs += [(forcing[n].gmst, forcing[n].erf, forcing[n].so2, hist.erf, hist.so2) for n in train]
    driver = fit_driver(runs, 8.0, 200.0)
    variants = {
        "simulated GMST, smoothed (oracle forcing)": {n: smooth(forcing[n].gmst) for n in SSP_STEMS},
        "driver GMST (as the emulator)": {
            n: driver.predict(forcing[n].erf, forcing[n].so2, hist.erf, hist.so2) for n in SSP_STEMS
        },
    }
    for label, gm in variants.items():
        x_fit = np.concatenate([design(gm[n]) for n in train])
        x_hold = design(gm[args.hold])
        pred = {}
        for k in truth[args.hold]:
            y_fit = np.concatenate([truth[n][k] for n in train])
            coef, *_ = np.linalg.lstsq(x_fit, y_fit, rcond=None)
            pred[k] = x_hold @ coef
        s = score_indices(truth[args.hold], pred, regions, lat)
        print(f"{label}: score {s['score']:.4f}")
        print("  " + " ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "score"))


if __name__ == "__main__":
    main()
