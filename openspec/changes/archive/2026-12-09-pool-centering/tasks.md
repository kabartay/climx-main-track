# Tasks

- [x] 1. `EmulatorConfig.center` and the pool-centering step in `cxe/application/emulator.py`, with a unit test
  (center 0 reproduces the old fields exactly; center 1 makes the analog members' monthly mean departure zero).
  Verify: `.venv/bin/python -m pytest -q`.
- [x] 2. `--center` in `scripts/validate.py`, `scripts/train.py` / `Settings`, used by `scripts/predict.py`.
  Verify: `--center 0` reproduces `d12_base` on ssp126 exactly.
- [x] 3. Proxy runs `--center 0.5` and `--center 1.0` (`--driver-all`, ssp126 and ssp370; tags `d13_c05`, `d13_c10`).
  Verify: proxy means recorded against 0.1115.
- [x] 4. (No value passed the proxy bar, so no three-fold or second-draw run was needed.) Passing values: standard three folds (tags `d13_c05s`, `d13_c10s`); winner and S2 on `--per-region 16`.
  Verify: three-fold mean at least 0.1366; second draw not below S2.
- [x] 5. (Nothing adopted, so nothing to train or stage.) Adopted variant: `scripts/train.py --tag s3 --center <c>`, `scripts/predict.py --model s3`,
  `check_submission`, staged as `submissions/next.parquet`. Verify: "submission ok".
- [x] 6. DESIGN.md D13 row with every result, failures included; REPRODUCE.md if adopted; gates pass.
