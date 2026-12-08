"""How much of the per-cell level and trend error is systematic, and how much is the truth run's own noise.

For each fold, index and cell, the residual r = truth - prediction over the 86 years is split into its mean (level),
its linear trend and the rest. Under pure noise with lag-1 autocorrelation rho, the expected squared mean is
s2 / n * (1 + rho) / (1 - rho) and the expected squared slope is s2 / sum((t - tbar)^2) * (1 + rho) / (1 - rho), where
s2 is the variance of the detrended residual. The ratio observed / expected, summed over cells, is about 1 when the
level (or trend) error is only noise and well above 1 when it is a systematic bias that a better emulator could remove.

Usage: .venv/bin/python scripts/analysis/noise_vs_bias.py <validate tag>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ("ssp126", "ssp370", "ssp585")


def main() -> None:
    """Print level and trend ratios per fold and index."""
    tag = sys.argv[1]
    for fold in FOLDS:
        pred = np.load(ROOT / "runs" / "validate" / f"{tag}__{fold}.npz")
        truth = np.load(ROOT / "runs" / "truth" / f"{fold}__s8.npz")
        print(f"\n{fold}: index  level obs/exp  trend obs/exp  level share of SSE  trend share  rho")
        for name in pred.files:
            r = (truth[name] - pred[name]).astype(np.float64)  # (years, cells)
            n = r.shape[0]
            t = np.arange(n) - (n - 1) / 2
            st2 = float(np.sum(t**2))
            mean = r.mean(axis=0)
            slope = (t[:, None] * (r - mean)).sum(axis=0) / st2
            resid = r - mean - slope * t[:, None]
            s2 = resid.var(axis=0, ddof=2)
            ok = s2 > 1e-9
            rho = np.zeros_like(s2)
            rho[ok] = np.sum(resid[1:, ok] * resid[:-1, ok], axis=0) / np.sum(resid[:, ok] ** 2, axis=0)
            rho = np.clip(rho, -0.5, 0.9)
            infl = (1 + rho) / (1 - rho)
            lev = np.sum(mean[ok] ** 2) / np.sum(s2[ok] / n * infl[ok])
            tre = np.sum(slope[ok] ** 2) / np.sum(s2[ok] / st2 * infl[ok])
            sse = np.sum(r[:, ok] ** 2, axis=0)
            lshare = float(np.mean(n * mean[ok] ** 2 / sse))
            tshare = float(np.mean(slope[ok] ** 2 * st2 / sse))
            print(
                f"  {name:7s} {lev:8.2f} {tre:12.2f} {lshare:16.3f} {tshare:13.3f} {float(np.median(rho[ok])):6.2f}"
            )


if __name__ == "__main__":
    main()
