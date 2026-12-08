"""Check the community full-resolution ClimX copy against the Hugging Face release and describe its layout.

Writes ``check.json``: per file the size and SHA-256 (to compare with the HF LFS object ids recorded in
``refs/hf_full_sha256.txt``), the NetCDF layout of one training file (variables, dtypes, chunking, compression),
and the session's CPU, RAM and disk. No data values are written.
"""

import glob
import hashlib
import json
import os
import shutil
import time

import netCDF4

out: dict[str, object] = {"files": {}}
paths = sorted(glob.glob("/kaggle/input/**/NorESM2-MM_r1i1p1f1_with_forcing_*.nc", recursive=True))
out["paths"] = paths
for path in paths:
    t0 = time.time()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(64 * 1024 * 1024):
            h.update(chunk)
    out["files"][os.path.basename(path)] = {
        "size": os.path.getsize(path),
        "sha256": h.hexdigest(),
        "seconds": round(time.time() - t0, 1),
    }
    print(os.path.basename(path), out["files"][os.path.basename(path)], flush=True)

layout: dict[str, object] = {}
train = [p for p in paths if p.endswith("train_ssp370.nc")]
if train:
    ds = netCDF4.Dataset(train[0])
    layout["dimensions"] = {k: len(v) for k, v in ds.dimensions.items()}
    for name, var in ds.variables.items():
        layout[name] = {
            "dims": list(var.dimensions),
            "dtype": str(var.dtype),
            "chunking": var.chunking() if hasattr(var, "chunking") else None,
            "filters": var.filters(),
        }
    ds.close()
out["layout_ssp370"] = layout
total, used, free = shutil.disk_usage("/kaggle/working")
out["machine"] = {
    "cpus": os.cpu_count(),
    "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
    "working_free_gb": round(free / 1e9, 1),
    "tmp_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1),
}
with open("/kaggle/working/check.json", "w") as f:
    json.dump(out, f, indent=1, default=str)
print(json.dumps(out["machine"]))
