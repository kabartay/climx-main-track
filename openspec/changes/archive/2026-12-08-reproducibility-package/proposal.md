# Reproducibility package

## Why

The top 6 at the deadline must hand the hosts a private repository with training and inference code, fitted
parameters, a README with exact commands, hardware and runtimes, fixed seeds, and inference that can save the daily
fields (`refs/forum/01_reproducibility_packages_top6.md`). Today the emulator is fitted inside `scripts/predict.py`,
nothing fitted is saved, and the daily fields exist only in memory.

## What Changes

- `scripts/train.py` fits the driver, the per-cell monthly patterns on all 27,871 land cells and the template draws
  (seeded), and saves them to `models/<tag>/` (the fitted parameters).
- `scripts/predict.py --model models/<tag>` loads them instead of fitting; `--save-daily K` writes the daily
  tas/tasmax/tasmin/pr of the first K realizations as netCDF.
- The template draws become an explicit input of `emulate_mean_indices` (chosen once by `choose_member_templates`),
  so the saved draws are the ones used.
- `scripts/reproduce.sh` runs data fetch, training, inference and assembly with fixed seeds.
- `REPRODUCE.md`: environment, commands, hardware, measured runtimes and memory, model description, how the
  hyperparameters were chosen, the selected final submission.

## Non-goals

- No change to the emulator's behaviour: the package must reproduce S2's chunks.
- No public release of fitted parameters or daily fields (derived from competition data).

## Falsified by

The packaged path (train, then predict from the saved model) not reproducing the S2 chunk files
`runs/predict/s2_m256_sc06/chunk_*.npz` on re-run chunks (any difference beyond float32 rounding).

## Cost

Local CPU only. One re-run of two chunks (about 10 min) and a peak-memory measurement.
