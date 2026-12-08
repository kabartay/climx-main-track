import numpy as np
import pandas as pd

from cxe.adapters.official import region_mask, rnnse_module
from cxe.domain.metric import score_indices


def test_matches_official_on_full_grid():
    rng = np.random.default_rng(0)
    mask, lats = region_mask()
    years, nlat, nlon = 6, 192, 288
    names = ["A", "B"]
    truth = {n: rng.normal(size=(years, nlat, nlon)) for n in names}
    truth["B"][:, :50] = 3.0  # constant cells are invalid
    pred = {n: truth[n] + rng.normal(scale=0.7, size=truth[n].shape) for n in names}
    sol = pd.DataFrame({n: truth[n].ravel() for n in names}).assign(row_id=np.arange(years * nlat * nlon))
    sub = pd.DataFrame({n: pred[n].ravel() for n in names}).assign(row_id=np.arange(years * nlat * nlon))
    official = rnnse_module().score(sol, sub, "row_id")
    land = np.flatnonzero(mask.ravel() >= 0)
    lat_cell = np.repeat(lats, nlon)[land]
    ours = score_indices(
        {n: truth[n].reshape(years, -1)[:, land] for n in names},
        {n: pred[n].reshape(years, -1)[:, land] for n in names},
        mask.ravel()[land],
        lat_cell,
    )
    assert abs(ours["score"] - official) < 1e-12
