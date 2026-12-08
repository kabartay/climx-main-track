"""Check the fast engine against the official code on a sample of native land cells of SSP3-7.0."""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cxe.adapters.fast_engine import FastIndexEngine  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.official_indices import OfficialIndexEngine  # noqa: E402

store = LandStore()
cells = np.random.default_rng(7).choice(27871, size=200, replace=False)
cells.sort()
V = ["tas", "tasmax", "tasmin", "pr"]
hist = {v: np.ascontiguousarray(store.daily("hist_train_1932_2014", v)[cells]) for v in V}
ssp = {v: np.ascontiguousarray(store.daily("train_ssp370", v)[cells]) for v in V}
t0 = time.time()
a = OfficialIndexEngine(hist, 1932).compute(ssp, 2015)
t1 = time.time()
b = FastIndexEngine(hist, 1932).compute(ssp, 2015)
t2 = time.time()
print(f"official {t1 - t0:.1f} s, fast {t2 - t1:.1f} s (incl. thresholds and compile)")
for k in a:
    print(f"{k:7s} max |diff| = {np.max(np.abs(a[k] - b[k])):.3g}")
