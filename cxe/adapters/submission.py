"""Write and check main-track submission files.

Rows are year (2015-2100), then latitude ascending, then longitude ascending on the 192 x 288 grid; columns
``row_id`` and the 15 indices. Land cells carry our predictions; ocean cells are not scored and keep the values of
the hosts' sample file (finite, as required).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxe.adapters.official import INDEX_COLUMNS, land_flat_index
from cxe.domain.errors import SubmissionError
from cxe.domain.types import Array

N_YEARS = 86
N_CELLS = 192 * 288
N_ROWS = N_YEARS * N_CELLS
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "raw" / "sample_submission.parquet"


def build_submission(land_pred: dict[str, Array], sample_path: Path = SAMPLE) -> pd.DataFrame:
    """Submission frame from land-cell predictions.

    Args:
        land_pred: Index name to array (86 years, 27,871 land cells), land cells in ascending flat order.
        sample_path: The hosts' sample submission (supplies the ocean cells).

    Returns:
        The submission frame.

    Raises:
        SubmissionError: If an index is missing or has the wrong shape.
    """
    land = land_flat_index()
    sample = pd.read_parquet(sample_path)
    out = pd.DataFrame({"row_id": np.arange(N_ROWS, dtype=np.int64)})
    for name in INDEX_COLUMNS:
        if name not in land_pred:
            raise SubmissionError(f"build_submission: index {name} missing")
        arr = np.asarray(land_pred[name], dtype=np.float64)
        if arr.shape != (N_YEARS, land.size):
            raise SubmissionError(f"build_submission: {name} has shape {arr.shape}, expected ({N_YEARS}, {land.size})")
        full = sample[name].to_numpy(dtype=np.float64).reshape(N_YEARS, N_CELLS).copy()
        full[:, land] = arr
        out[name] = full.ravel()
    check_submission(out)
    return out


def check_submission(frame: pd.DataFrame) -> None:
    """Check rows, columns, order and finiteness.

    Args:
        frame: Candidate submission.

    Raises:
        SubmissionError: On the first violation found.
    """
    expected = ["row_id", *INDEX_COLUMNS]
    if list(frame.columns) != expected:
        raise SubmissionError(f"columns {list(frame.columns)} != {expected}")
    if len(frame) != N_ROWS:
        raise SubmissionError(f"{len(frame)} rows, expected {N_ROWS}")
    if not np.array_equal(frame["row_id"].to_numpy(), np.arange(N_ROWS)):
        raise SubmissionError("row_id is not 0..N-1 in order")
    values = frame[list(INDEX_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise SubmissionError("NaN or infinite values")
