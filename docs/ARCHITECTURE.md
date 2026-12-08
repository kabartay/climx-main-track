# Architecture

Package `cxe` (ClimX emulator). Layers point inwards; `tests/test_architecture.py` enforces the rule.

```
interfaces   CLI (python -m cxe ...)                     -> application, adapters, domain
adapters     NetCDF/xarray readers, official index code, official metric, submission files, run store
application  use cases: fit emulator, generate realizations, score a candidate, build a submission
indices      numpy + numba: exact re-implementation of the 15 official indices      -> domain
domain       numpy-only: grids, calendars, emulator maths, metric, statistics, errors
```

| Layer | May import | Third-party |
|---|---|---|
| `domain` | `domain` | numpy |
| `application` | `domain`, `application` | numpy |
| `indices` | `domain`, `indices` | numpy, numba |
| `adapters` | `domain`, `application`, `indices`, `adapters` | anything in `requirements.txt` |
| `interfaces` | all | anything in `requirements.txt` |

Ports (protocols in `application`) are filled by adapters: a field source (daily fields of a scenario), an index
calculator (wraps `refs/ClimX/src/indices_xclim.py`), a scorer (wraps `refs/ClimX/rnNSE.py`), a submission writer.
The hosts' code is imported from `refs/ClimX`, never copied.

Errors: every deliberate error is a subclass of `CxeError` (`cxe/domain/errors.py`).

## Modules

| Module | Role |
|---|---|
| `domain/driver.py` | Forced GMST from GHG ERF and global SO2 (two timescales) |
| `domain/pattern.py` | Per-cell, per-month regression of monthly statistics on the predictors |
| `domain/analog.py` | Template years per target year and member (same for all cells) |
| `domain/metric.py` | Region-wise nNSE on any cell set (equals `rnNSE.py` on the full grid, `tests/domain/test_metric.py`) |
| `indices/fast.py` | The 15 indices, bit-identical to the hosts' code (`tests/indices/test_fast_vs_official.py`) |
| `application/emulator.py` | Fit patterns, build realizations, plain mean of indices; `IndexEngine` port |
| `adapters/full_release.py` | Download, verify and reduce the full release to land-cell float32 arrays |
| `adapters/land_store.py` | Memory-mapped access to those arrays |
| `adapters/lite.py` | Driver inputs (global means, forcings) from the lite files |
| `adapters/official.py`, `official_indices.py` | Hosts' metric, AR6 mask and index code (reference engine) |
| `adapters/fast_engine.py` | `IndexEngine` over `indices/fast.py` |
| `adapters/submission.py` | Build and check submission frames |
| `adapters/aerosol.py` | AR6-region annual aerosol means from the full-resolution forcings (diagnostics) |
| `adapters/model_store.py` | Save and load the fitted parameters (`models/<tag>/`) |
| `adapters/daily_writer.py` | Emulated daily fields to netCDF, one file per realization and chunk |
| `interfaces/pipeline.py` | Settings, driver fit, predictors and training runs shared by training and inference |
| `scripts/validate.py` | Leave-one-SSP-out on a stratified native cell sample |
| `scripts/train.py` | Fit driver, patterns and template draws on all land cells, save `models/<tag>/` |
| `scripts/predict.py` | SSP2-4.5 from a saved model on all land cells in chunks (optionally saving daily fields), then the submission file |
| `scripts/reproduce.sh` | Environment, data, training, inference and assembly in one run (`REPRODUCE.md`) |
