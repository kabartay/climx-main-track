# Tasks

- [x] 1. S2 baseline on the proxy (`--driver-all`, folds ssp126 and ssp370, tag `d12_base`).
  Verify: both JSONs exist; record the mean in DESIGN.md.
- [x] 2. Variants `--so2`, `--aer-region SO2`, `--tau-fast 5` on the proxy (tags `d12_so2`, `d12_aerso2`, `d12_tau5`).
  Verify: proxy means recorded against the baseline.
- [x] 3. (No variant passed the proxy bar, so no three-fold run was needed.) Any variant above the baseline by more than 0.002: standard three folds without `--driver-all`.
  Verify: three-fold mean not below 0.1366.
- [x] 4. (Nothing adopted, so nothing to train or stage.) Adopted variant: `scripts/train.py`, `scripts/predict.py --model`, `check_submission`, staged as
  `submissions/next.parquet`. Verify: "submission ok".
- [x] 5. DESIGN.md D12 row with every result, failures included; gates pass.
