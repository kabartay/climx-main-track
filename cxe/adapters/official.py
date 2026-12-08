"""The hosts' official scorer and grid, imported from the local clone ``refs/ClimX`` (never copied).

``rnNSE.py`` is the exact main-track metric and carries the AR6 land-region mask of the 192 x 288 grid.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array

CLIMX_REPO = Path(__file__).resolve().parents[2] / "refs" / "ClimX"
INDEX_COLUMNS = (
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII",
)  # fmt: skip


@cache
def rnnse_module() -> ModuleType:
    """Import ``rnNSE.py`` from the hosts' repository clone.

    Returns:
        The imported module.

    Raises:
        DataError: If the clone is missing.
    """
    if not (CLIMX_REPO / "rnNSE.py").exists():
        raise DataError(f"{CLIMX_REPO}/rnNSE.py missing: git clone https://github.com/IPL-UV/ClimX.git refs/ClimX")
    if str(CLIMX_REPO) not in sys.path:
        sys.path.insert(0, str(CLIMX_REPO))
    import importlib

    return importlib.import_module("rnNSE")


def region_mask() -> tuple[Array, Array]:
    """AR6 region code per cell of the 192 x 288 grid (-1 outside land) and the latitudes.

    Returns:
        ``(mask, lats)``: int16 array (192, 288) and float64 array (192,).
    """
    mask: Array
    lats: Array
    mask, lats = rnnse_module()._decode_mask()
    return mask, lats


def land_flat_index() -> Array:
    """Flat indices of the 27,871 scored land cells, ascending.

    Returns:
        int64 array of flat indices into the 192 x 288 grid.
    """
    mask, _ = region_mask()
    return np.flatnonzero(mask.ravel() >= 0)
