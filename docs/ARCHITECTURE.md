# Architecture

Package `cxe` (ClimX emulator). Layers point inwards; `tests/test_architecture.py` enforces the rule.

```
interfaces   CLI (python -m cxe ...)                     -> application, adapters, domain
adapters     NetCDF/xarray readers, official index code, official metric, submission files, run store
application  use cases: fit emulator, generate realizations, score a candidate, build a submission
domain       numpy-only: grids, calendars, emulator maths, statistics, errors
```

| Layer | May import | Third-party |
|---|---|---|
| `domain` | `domain` | numpy |
| `application` | `domain`, `application` | numpy |
| `adapters` | `domain`, `application`, `adapters` | anything in `requirements.txt` |
| `interfaces` | all | anything in `requirements.txt` |

Ports (protocols in `application`) are filled by adapters: a field source (daily fields of a scenario), an index
calculator (wraps `refs/ClimX/src/indices_xclim.py`), a scorer (wraps `refs/ClimX/rnNSE.py`), a submission writer.
The hosts' code is imported from `refs/ClimX`, never copied.

Errors: every deliberate error is a subclass of `CxeError` (`cxe/domain/errors.py`).
