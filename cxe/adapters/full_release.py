"""Extract the scored variables of the full-resolution ClimX release into compact land-cell arrays.

The Hugging Face release (``isp-uv-es/ClimX``, ``full/``) stores each daily variable as one gzip chunk per day and
full 192 x 288 map. Only ``tas``, ``tasmax``, ``tasmin`` and ``pr`` feed the 15 scored indices and only AR6 land
cells are scored, so each file is reduced to float32 arrays of shape (land cells, days), cell-major, stored as raw
``.f32`` files next to a JSON description. Values are copied bit for bit; nothing is rescaled.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from cxe.domain.errors import DataError
from cxe.domain.types import Array

HF_BASE = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/"
PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_"
DAILY_VARIABLES = ("tas", "tasmax", "tasmin", "pr")
GLOBAL_FORCINGS = ("CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC")
AEROSOL_FORCINGS = ("BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI")
DAYS_PER_BLOCK = 512


@dataclass(frozen=True)
class ReleaseFile:
    """One file of the full release.

    Attributes:
        stem: File name without the common prefix and ``.nc`` (e.g. ``train_ssp370``).
        size: Size in bytes listed by Hugging Face.
        sha256: LFS object id listed by Hugging Face.
    """

    stem: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        """Full file name."""
        return f"{PREFIX}{self.stem}.nc"

    @property
    def url(self) -> str:
        """Download URL."""
        return HF_BASE + self.name


def read_manifest(path: Path) -> dict[str, ReleaseFile]:
    """Read the release manifest written from the Hugging Face API (name, size, sha256 per line).

    Args:
        path: Manifest file, e.g. ``refs/hf_full_sha256.txt``.

    Returns:
        Release files keyed by stem.

    Raises:
        DataError: If a line does not have three fields or a name lacks the common prefix.
    """
    files: dict[str, ReleaseFile] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 3 or not parts[0].startswith(PREFIX):
            raise DataError(f"{path}: malformed manifest line {line!r}")
        stem = parts[0][len(PREFIX) : -len(".nc")]
        files[stem] = ReleaseFile(stem=stem, size=int(parts[1]), sha256=parts[2])
    return files


def download(file: ReleaseFile, target: Path) -> None:
    """Download a release file with curl (resumable) and check its size and SHA-256.

    Args:
        file: The release file.
        target: Local path of the download.

    Raises:
        DataError: If curl fails or the size or hash differs from the manifest.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (target.exists() and target.stat().st_size == file.size):
        result = subprocess.run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(target), file.url], check=False)
        if result.returncode != 0:
            raise DataError(f"{file.name}: curl exited with {result.returncode}")
    if target.stat().st_size != file.size:
        raise DataError(f"{file.name}: size {target.stat().st_size} != manifest {file.size}")
    digest = subprocess.run(["shasum", "-a", "256", str(target)], capture_output=True, text=True, check=True)
    if digest.stdout.split()[0] != file.sha256:
        raise DataError(f"{file.name}: sha256 differs from the Hugging Face manifest")


def extract(source: Path, land_flat_index: Array, out_dir: Path, stem: str) -> dict[str, object]:
    """Copy the daily scored variables on land cells, and all forcings, out of one release file.

    Args:
        source: The downloaded NetCDF file.
        land_flat_index: Flat indices (into the 192 x 288 grid) of the land cells to keep, ascending.
        out_dir: Directory for the ``<stem>__<variable>.f32`` arrays and ``<stem>.json``.
        stem: Release file stem, used in output names.

    Returns:
        The description written to ``<stem>.json``.

    Raises:
        DataError: If a variable has an unexpected shape.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {"stem": stem, "cells": int(land_flat_index.size), "arrays": {}}
    arrays: dict[str, object] = {}
    with h5py.File(source, "r") as h5:
        for name in ("lat", "lon", "time", "time_month", "time_year"):
            if name in h5:
                arrays[name] = {"length": int(h5[name].shape[0])}
                np.save(out_dir / f"{stem}__{name}.npy", h5[name][...])
        for name in GLOBAL_FORCINGS:
            if name in h5:
                np.save(out_dir / f"{stem}__{name}.npy", h5[name][...].astype(np.float32))
                arrays[name] = {"shape": list(h5[name].shape)}
        for name in AEROSOL_FORCINGS:
            if name in h5:
                data = h5[name][...].astype(np.float32)
                np.save(out_dir / f"{stem}__{name}.npy", data)
                arrays[name] = {"shape": list(data.shape)}
        for name in DAILY_VARIABLES:
            if name not in h5:
                continue
            var = h5[name]
            if var.ndim != 4 or var.shape[2:] != (192, 288):
                raise DataError(f"{source.name}: {name} has shape {var.shape}, expected (S, T, 192, 288)")
            n_scen, n_days = var.shape[0], var.shape[1]
            target = out_dir / f"{stem}__{name}.f32"
            out = np.memmap(target, dtype=np.float32, mode="w+", shape=(n_scen, land_flat_index.size, n_days))
            t0 = time.time()
            for s in range(n_scen):
                for d0 in range(0, n_days, DAYS_PER_BLOCK):
                    d1 = min(n_days, d0 + DAYS_PER_BLOCK)
                    block = var[s, d0:d1].reshape(d1 - d0, -1)[:, land_flat_index]
                    out[s, :, d0:d1] = block.T
            out.flush()
            del out
            arrays[name] = {"shape": [n_scen, int(land_flat_index.size), n_days], "seconds": round(time.time() - t0)}
    meta["arrays"] = arrays
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    return meta
