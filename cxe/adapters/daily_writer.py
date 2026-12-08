"""Write emulated daily fields to netCDF, one file per realization and chunk of land cells.

Each file has dimensions ``(cell, time)``: ``tas``, ``tasmax``, ``tasmin`` (K) and ``pr`` (kg m-2 s-1) as float32,
``lat`` and ``lon`` per cell, ``cell_index`` (flat index into the 192 x 288 grid, row-major in lat then lon) and
``time`` in days since 2015-01-01 on the noleap calendar. Concatenate the chunks of one realization along ``cell``,
e.g. ``xarray.open_mfdataset(sorted(glob("member_000/*.nc")), combine="nested", concat_dim="cell")``. Only the
scored land cells are emulated; ocean cells are not produced.
"""

from __future__ import annotations

from pathlib import Path

import h5netcdf
import numpy as np

from cxe.domain.types import Array

UNITS = {"tas": "K", "tasmax": "K", "tasmin": "K", "pr": "kg m-2 s-1"}


def write_daily_chunk(
    path: Path,
    fields: dict[str, Array],
    lat: Array,
    lon: Array,
    cell_index: Array,
    start_year: int,
) -> None:
    """Write one realization's daily fields on one chunk of land cells.

    Args:
        path: Output file (parent directories are created; an existing file is replaced).
        fields: Variable to array (cells, days).
        lat: Latitude of each cell (degrees north).
        lon: Longitude of each cell (degrees east).
        cell_index: Flat grid index of each cell.
        start_year: Calendar year of the first day.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    cells, days = next(iter(fields.values())).shape
    with h5netcdf.File(tmp, "w") as f:
        f.dimensions = {"cell": cells, "time": days}
        t = f.create_variable("time", ("time",), "i4")
        t[:] = np.arange(days, dtype=np.int32)
        t.attrs["units"] = f"days since {start_year}-01-01"
        t.attrs["calendar"] = "noleap"
        for name, values, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            v = f.create_variable(name, ("cell",), "f8")
            v[:] = values
            v.attrs["units"] = units
        ci = f.create_variable("cell_index", ("cell",), "i8")
        ci[:] = cell_index
        ci.attrs["long_name"] = "flat index into the 192 x 288 grid (lat-major)"
        for name, arr in fields.items():
            v = f.create_variable(name, ("cell", "time"), "f4", chunks=(min(cells, 256), min(days, 365)))
            v[:] = arr
            v.attrs["units"] = UNITS.get(name, "")
    tmp.replace(path)
