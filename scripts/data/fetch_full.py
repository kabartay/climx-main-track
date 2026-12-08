"""Download the full-resolution release file by file, keep land cells of the scored variables, delete the file.

Usage: ``.venv/bin/python scripts/data/fetch_full.py [stem ...]`` (default: every daily-field file, then the
forcings). The next file downloads while the current one is extracted. Already extracted stems are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cxe.adapters.full_release import download, extract, read_manifest  # noqa: E402
from cxe.adapters.official import land_flat_index  # noqa: E402
from cxe.domain.errors import DataError  # noqa: E402

ORDER = (
    "hist_train_1932_2014",
    "train_ssp370",
    "train_ssp126",
    "train_ssp585",
    "hist_train_1850_1931",
    "forcings_all",
    "test_forcings_ssp245",
)
RAW = ROOT / "data" / "full" / "raw"
OUT = ROOT / "data" / "full" / "land"


def main(stems: list[str]) -> None:
    """Fetch and extract the given stems in order.

    Args:
        stems: Release file stems; empty means ``ORDER``.

    Raises:
        DataError: If a stem is not in the release manifest ``refs/hf_full_sha256.txt``.
    """
    manifest = read_manifest(ROOT / "refs" / "hf_full_sha256.txt")
    unknown = [s for s in stems if s not in manifest]
    if unknown:
        raise DataError(f"refs/hf_full_sha256.txt has no stem {unknown}; known: {sorted(manifest)}")
    todo = [s for s in (stems or list(ORDER)) if not (OUT / f"{s}.json").exists()]
    land = land_flat_index()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(download, manifest[todo[0]], RAW / manifest[todo[0]].name) if todo else None
        for i, stem in enumerate(todo):
            t0 = time.time()
            if pending is None:
                raise DataError(f"fetch_full: no download scheduled for {stem}")
            pending.result()
            print(f"{stem}: downloaded and verified ({time.time() - t0:.0f} s wait)", flush=True)
            nxt = todo[i + 1] if i + 1 < len(todo) else None
            pending = pool.submit(download, manifest[nxt], RAW / manifest[nxt].name) if nxt else None
            t1 = time.time()
            meta = extract(RAW / manifest[stem].name, land, OUT, stem)
            (RAW / manifest[stem].name).unlink()
            print(f"{stem}: extracted in {time.time() - t1:.0f} s: {meta['arrays']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fetch full-resolution release files and keep their land cells.")
    ap.add_argument("stems", nargs="*", help=f"release file stems (default, in order: {' '.join(ORDER)})")
    main(ap.parse_args().stems)
