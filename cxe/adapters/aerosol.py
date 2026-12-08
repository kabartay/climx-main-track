"""Regional aerosol predictors from the full-resolution SO2 forcing maps.

For each AR6 land region: the cos-latitude weighted mean of monthly SO2 over the region's land cells, averaged per
year. Runs: historical (1850-2014, from the 1932-2014 file, which carries the whole forcing record), the training
SSPs and SSP2-4.5 (2015-2100).
"""

from __future__ import annotations

import numpy as np

from cxe.adapters.land_store import LandStore
from cxe.adapters.official import region_mask
from cxe.domain.errors import DataError
from cxe.domain.types import Array

STEMS = {
    "historical": "hist_train_1932_2014",
    "ssp126": "train_ssp126",
    "ssp370": "train_ssp370",
    "ssp585": "train_ssp585",
    "ssp245": "test_forcings_ssp245",
}


def regional_annual(run: str, var: str = "SO2", store: LandStore | None = None) -> tuple[Array, Array]:
    """Annual regional means of an aerosol forcing.

    Args:
        run: ``historical``, ``ssp126``, ``ssp245``, ``ssp370`` or ``ssp585``.
        var: Forcing variable (``SO2``, ``SO4_PR``, ``BC_AX``, ...).
        store: Land store (default location if None).

    Returns:
        ``(values, codes)``: array (years, regions) and the region codes in column order.

    Raises:
        DataError: If the run is unknown or months are not whole years.
    """
    if run not in STEMS:
        raise DataError(f"regional_annual: unknown run {run}")
    store = store or LandStore()
    maps = np.load(store.root / f"{STEMS[run]}__{var}.npy", mmap_mode="r")[0]  # (months, 192, 288)
    if maps.shape[0] % 12:
        raise DataError(f"{run} {var}: {maps.shape[0]} months is not whole years")
    mask, lats = region_mask()
    codes = np.unique(mask[mask >= 0])
    w = np.cos(np.deg2rad(lats))[:, None] * np.ones(mask.shape[1])[None, :]
    flat = maps.reshape(maps.shape[0], -1).astype(np.float64)
    out = np.empty((maps.shape[0] // 12, codes.size))
    for j, code in enumerate(codes):
        sel = (mask == code).ravel()
        ww = w.ravel()[sel]
        monthly = flat[:, sel] @ ww / ww.sum()
        out[:, j] = monthly.reshape(-1, 12).mean(axis=1)
    return out, codes
