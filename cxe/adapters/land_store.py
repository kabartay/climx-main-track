"""Read access to the land-cell arrays written by ``scripts/data/fetch_full.py``.

Each release file stem has ``<stem>.json`` and ``<stem>__<var>.f32`` arrays of shape (scenarios, land cells, days),
cell-major, float32, plus ``.npy`` forcings and coordinates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array

LAND_DIR = Path(__file__).resolve().parents[2] / "data" / "full" / "land"


@dataclass(frozen=True)
class LandStore:
    """Land-cell arrays of the full release.

    Attributes:
        root: Directory with the extracted arrays.
    """

    root: Path = LAND_DIR

    def stems(self) -> list[str]:
        """Extracted release stems.

        Returns:
            Stem names with a description file.
        """
        return sorted(p.stem for p in self.root.glob("*.json"))

    def daily(self, stem: str, var: str, scenario: int = 0) -> Array:
        """Memory-mapped daily array of one variable.

        Args:
            stem: Release file stem, e.g. ``train_ssp370``.
            var: ``tas``, ``tasmax``, ``tasmin`` or ``pr``.
            scenario: Index along the scenario axis.

        Returns:
            Read-only float32 memmap (land cells, days).

        Raises:
            DataError: If the stem or variable was not extracted.
        """
        meta_path = self.root / f"{stem}.json"
        if not meta_path.exists():
            raise DataError(f"{meta_path} missing: run scripts/data/fetch_full.py {stem}")
        arrays = json.loads(meta_path.read_text())["arrays"]
        if var not in arrays:
            raise DataError(f"{stem}: variable {var} not extracted")
        shape = tuple(arrays[var]["shape"])
        mm = np.memmap(self.root / f"{stem}__{var}.f32", dtype=np.float32, mode="r", shape=shape)
        out: Array = mm[scenario]
        return out

    def array(self, stem: str, name: str) -> Array:
        """A saved ``.npy`` array (forcings, coordinates).

        Args:
            stem: Release file stem.
            name: Array name, e.g. ``CO2_LBC`` or ``SO2``.

        Returns:
            The loaded array.

        Raises:
            DataError: If it is missing.
        """
        path = self.root / f"{stem}__{name}.npy"
        if not path.exists():
            raise DataError(f"{path} missing")
        out: Array = np.load(path, allow_pickle=False)
        return out
