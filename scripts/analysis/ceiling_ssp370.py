"""How much of each index can a smooth forced signal explain? In-sample per-cell fits on the SSP3-7.0 truth.

Not a submittable model (it fits the truth); an upper reference for a deterministic emulator.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.argv = [sys.argv[0]]
from cxe.adapters.fast_engine import FastIndexEngine  # noqa: E402
from cxe.adapters.land_store import LandStore  # noqa: E402
from cxe.adapters.lite import load_driver_inputs  # noqa: E402
from cxe.domain.metric import score_indices  # noqa: E402
from scripts.validate import sample_cells  # noqa: E402

store = LandStore()
cells, regions, lat = sample_cells(8, seed=12345)
V = ["tas", "tasmax", "tasmin", "pr"]
hist = {v: np.ascontiguousarray(store.daily("hist_train_1932_2014", v)[cells]) for v in V}
ssp = {v: np.ascontiguousarray(store.daily("train_ssp370", v)[cells]) for v in V}
truth = FastIndexEngine(hist, 1932).compute(ssp, 2015)
g = load_driver_inputs()["ssp370"].gmst
smooth = np.convolve(np.pad(g, 5, mode="edge"), np.ones(11) / 11, mode="valid")
last = (np.arange(86) == 85).astype(float)
for label, x in (("linear in smoothed GMST", np.column_stack([np.ones(86), smooth])),
                 ("linear in GMST + 2100 dummy", np.column_stack([np.ones(86), smooth, last])),
                 ("quadratic in year", np.column_stack([np.ones(86), np.arange(86), np.arange(86) ** 2]))):
    pred = {}
    for k, y in truth.items():
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred[k] = x @ coef
    s = score_indices(truth, pred, regions, lat)
    print(f"{label}: score {s['score']:.4f} | " + " ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "score"))
