# Tasks

- [x] 1. Template draws are an explicit argument of `emulate_mean_indices`; `choose_member_templates` picks them.
  Verify: `.venv/bin/python -m pytest -q` and one validation fold equal to its earlier score
  (`scripts/validate.py --hold ssp370 --members 256 --scale 0.6 --tag repro_check`, expected 0.18173974642693).
  MEASURED: 0.1817397464269344, identical; 27 tests pass.
- [x] 2. `cxe/adapters/model_store.py` saves and loads the fitted parameters; `scripts/train.py` writes
  `models/<tag>/`. Verify: unit test round trip; `scripts/train.py --tag s2` completes.
  MEASURED: `tests/test_model_store_daily.py` passes; training 210 s, peak RSS 4.7 GB, `models/s2/` 36 MB.
- [x] 3. `scripts/predict.py --model` loads the saved model; `--save-daily K` writes netCDF daily fields.
  Verify: re-run chunks 0 and 27 equal to the S2 chunk files; a saved member opens with xarray.
  MEASURED: chunks 0 and 27 identical to S2 (max difference 0.0); 209 s and 177 s, peak RSS 12.0 GB; member 0 of
  chunk 27 opens with xarray, 871 cells x 31,389 days, 491 MB.
- [x] 4. `scripts/reproduce.sh` and `REPRODUCE.md` (commands, hardware, runtimes, memory, method, hyperparameters,
  final submission). Verify: commands in the file match the scripts' options; runtimes are MEASURED.
  MEASURED: `bash -n scripts/reproduce.sh`; steps 5-6 timed above; download times from `logs/fetch_full.log`.
- [x] 5. Docs: README, ARCHITECTURE, DESIGN. Verify: gates pass.
  MEASURED: ruff, mypy strict, 27 tests pass.
