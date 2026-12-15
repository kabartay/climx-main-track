# Reproducibility package

Everything needed to rebuild the submission from the ClimX data: environment, data, training, inference (which can
also save the daily fields), measured hardware, runtimes and memory, the method, and how every setting was chosen.
Licence: Apache-2.0 ([LICENSE](LICENSE)).

## Selected final submission

| Kaggle submission | File | Model | Public score | Private score |
|---|---|---|---|---|
| 59572550 (S2, picked by the owner 2026-12-09) | `submissions/s2_m256_sc06.parquet` | `models/s2/` | 0.09714 | 0.09714 |
| 59670461 (S3, second final, owner 2026-12-10) | `submissions/s3.parquet` | `models/s3/` | 0.09765 | 0.09765 |

Final result (2026-12-15, after the deadline): 0.09765 (S3), rank 212 of 475 teams on the leaderboard shown after
the close. Private and public scores are identical for every submission.

Model `s2` is the defaults of `scripts/train.py`; `s3` is `scripts/train.py --tag s3 --members 512 --tau-fast 5 --seed 1`
(D14 in `docs/DESIGN.md`). S3's inference ran on a 64-vCPU Linux instance (14 parts x 4 threads, 31 min); the Mac
needs about twice S2's time at 512 members. Every submission and its score is in
[docs/DESIGN.md](docs/DESIGN.md) section 5.

## One command

```bash
scripts/reproduce.sh s2 3     # model tag, parallel inference processes
```

It runs steps 1 to 6 below and ends with `submission ok: submissions/s2.parquet`. Each inference process uses CPU
cores / processes numba threads; set `THREADS=n` to override (results do not depend on it).

## Requirements

- Hardware used (MEASURED): Apple M3 Max (16 CPU cores), 64 GB RAM, macOS 27.2. **CPU only, no accelerator.**
- Python 3.12 with the pinned packages in `requirements.txt` (xclim 0.59.1, xarray 2024.07.0, numpy 2.1.1,
  pandas 2.2.3, as in the hosts' `environment.yml`), plus numba and h5netcdf; `uv`, `git`, `curl`.
- A Kaggle API token with the competition rules accepted (lite data and sample submission).
- Disk: about 125 GB free during the download (two 33 GB release files at a time); 57 GB stay afterwards.

## Steps

| Step | Command | Runtime (MEASURED) | Peak memory (MEASURED) |
|---|---|---|---|
| 1. Environment | `uv venv --python 3.12 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements-dev.txt -e .` | about 1 min | |
| 2. Hosts' code (metric, index code, AR6 mask) | `git clone https://github.com/IPL-UV/ClimX.git refs/ClimX && git -C refs/ClimX checkout 142de0941414cf4b113dd44d2187b46aa53b5ae2` | seconds | |
| 3. Kaggle lite data | `kaggle competitions download climx-main-track -p data/raw && (cd data/raw && unzip -q climx-main-track.zip)` | about 1 min (760 MB) | |
| 4. Full-resolution data | `.venv/bin/python scripts/data/fetch_full.py hist_train_1932_2014 train_ssp126 train_ssp370 train_ssp585` | about 30 min (4 x 32-33 GB at about 90 MB/s; extraction 94-133 s per file, overlapped with the next download) | |
| 5. Training | `.venv/bin/python -W ignore scripts/train.py --tag s2` | 210 s | 4.7 GB |
| 6. Inference | `NUMBA_NUM_THREADS=3 .venv/bin/python -W ignore scripts/predict.py --model s2 --part k/3` for k = 0, 1, 2 in parallel, then once more without `--part` to assemble | 175-400 s per chunk of 1,000 cells with 3 threads (load-dependent); S2 took about 2,600 s wall with 3 parts in parallel | 12.0 GB per process |

Step 4 checks every file against the sha256 in `refs/hf_full_sha256.txt` and keeps only the scored land cells
(27,871 of 55,296) of tas, tasmax, tasmin and pr as float32 (bit-exact copies), then deletes the file. Inference with
one process (`--part 0/1`) takes 28 chunks x 175-400 s, 1.5 to 3 hours on this machine; it is resumable
(finished chunks under `runs/predict/<tag>/` are skipped).

`--engine official` computes the indices with the hosts' xclim code instead of the exact re-implementation in
`cxe/indices/fast.py` (difference 0.0 on 14 indices and at most 1.1e-5 mm/day on SDII, float32 summation order;
[docs/DESIGN.md](docs/DESIGN.md) D2). It is about 600 times slower.

## Outputs

- `models/<tag>/`: the fitted parameters (see below), 36 MB.
- `runs/predict/<tag>/chunk_<first cell>.npz`: mean indices (86 years x cells) per chunk of 1,000 land cells.
- `submissions/<tag>.parquet`: the submission (4,755,456 rows: 86 years x 192 x 288; ocean cells copied from the
  sample submission, they are not scored).

### Daily fields

`scripts/predict.py --model s2 --save-daily K` also writes the daily tas, tasmax, tasmin (K) and pr (kg m-2 s-1) of
the first K realizations, one netCDF file per realization and chunk:
`runs/daily/<tag>/member_<k>/cells_<first cell>.nc`, dimensions `(cell, time)`, with each cell's latitude,
longitude and flat index into the 192 x 288 grid, and time in days since 2015-01-01 (noleap). One realization is
about 15 GB (491 MB per 871-cell chunk, MEASURED). Open one realization with

```python
import glob, xarray as xr
ds = xr.open_mfdataset(sorted(glob.glob("runs/daily/s2/member_000/*.nc")), combine="nested", concat_dim="cell")
```

Only land cells are emulated. The submission's index maps are the plain mean over the realizations of the indices of
these daily fields.

### Fitted parameters

`models/<tag>/` holds `model.json` (settings, seed, driver timescales and coefficients), `patterns.npz` (per-cell
monthly pattern coefficients) and `templates.npz` (the template draws and the pool they index). They are not tracked
in git because they are derived from the competition data; they are attached to the release
[`package-s2`](https://github.com/kabartay/climx-main-track/releases/tag/package-s2) as `models-s2.tar.gz`
(35.7 MB, sha256 `6d0831493a8e84a081ca8dd87ed580a17cba1178f04e5c097b840051cc08587d`; unpack with
`tar -C models -xzf models-s2.tar.gz`). Model `s3` is attached to
[`package-s3`](https://github.com/kabartay/climx-main-track/releases/tag/package-s3) as `models-s3.tar.gz`
(35.8 MB, sha256 `39a78d15487caf7293d24f4e0e941e1a69a672004e08e40fb8b1529b55dc901d`). Step 5 regenerates them in
about 4 minutes. Inference also needs the training daily fields (step 4), because the emulator resamples their
weather (see Method).

## Method

An analog emulator: forced change from pattern scaling, weather from resampled training years.

1. **Driver.** Annual global-mean temperature (GMST) as a two-timescale linear response (e-folding 8 and 200 years)
   to greenhouse-gas effective radiative forcing (CO2, CH4, N2O and CFC concentrations through the fixed AR5
   expressions) plus a global SO2 term, fitted by least squares on the historical run and the three training SSPs.
   It gives the forced GMST of SSP2-4.5 from its forcings.
2. **Patterns.** Per land cell and calendar month, the mean and log standard deviation of tas, tasmax and tasmin and
   the log mean of pr are linear in forced GMST, fitted on every complete year of the historical run (1932-2014)
   and the three SSPs.
3. **Templates.** For every target year and realization a training year is drawn with weights that fall off with
   the distance in forced GMST (scale 0.6 K, systematic resampling); in the first years a share (0.6, decaying
   with an e-folding of 1.5 years) comes from the same calendar year of a training SSP, which shares the
   historical run's ocean state. The draws are seeded (seed 0) and are the same for every cell.
4. **Transform.** The template year's daily values move from its own forced statistics to the target year's:
   temperatures by mean shift and anomaly rescaling, precipitation by the ratio of monthly means; monthly
   statistics become daily by periodic interpolation between mid-months.
5. **Indices.** The 15 indices of each of the 256 realizations are computed from the daily fields (percentile
   thresholds from the historical 1961-1990 base period, as in the official code) and averaged (plain mean, the only
   operation the hosts allow on index maps). Year 2100 has 364 days in the data and in the emulated fields alike.

No external data and no pre-trained model are used; all inputs are the ClimX files.

## How the settings were chosen

All by leave-one-SSP-out validation on the training scenarios (driver and patterns fitted without the held-out SSP,
official metric on official-equivalent indices, 368 stratified land cells: 8 per AR6 region, seed 12345); never on
leaderboard scores. Seed-to-seed spread of the mean score: 0.0003. Details and every rejected variant:
[docs/DESIGN.md](docs/DESIGN.md) D3 to D9.

| Setting | Value | Evidence (mean of the three folds unless stated) |
|---|---|---|
| Driver timescales | 8 and 200 years | held-out SSP3-7.0 GMST RMSE 0.17 K (noise floor 0.144 K); 8 beat 2 and 4 on every fold (D3) |
| Realizations | 256 | 64: 0.1344, 128: 0.1362, 256: 0.1386, 512: 0.1388 (D5) |
| Analog scale | 0.6 K | 0.15 K: 0.1270, 0.6 K: 0.1355, 1.0 K: 0.1371 at 256 vs 0.1386 at 0.6 (D5) |
| Same-year share and decay | 0.6, 1.5 years | none: 0.1374; longer persistence 0.1121 to 0.1355 (D6) |
| Std rescaling | on | off: 0.1335 (D6) |
| Pattern predictors | intercept and forced GMST | + SO2 0.1326, + GMST squared 0.1311, regional aerosol and slow terms worse (D6, D9) |
| Seed | 0 | fixed before any run |

Folds with the chosen settings: SSP1-2.6 0.0149, SSP3-7.0 0.1817, SSP5-8.5 0.2191, mean 0.1386.

## Reproducibility checks (MEASURED)

- Splitting fitting from inference changed nothing: the SSP3-7.0 validation fold scores 0.1817397464269344 before
  and after.
- The packaged path (step 5, then step 6 from the saved model) reproduces the submitted S2 run: chunks 0 and 27
  recomputed from `models/s2/` equal the S2 chunk files exactly (maximum difference 0.0 on all 15 indices).
- Saving the daily fields (`--save-daily 1`, chunk 27, 871 cells) adds no visible time (175 s for the chunk) and
  writes 491 MB.
- The index engine runs cells in parallel but each cell sequentially, so results do not depend on the thread count.
- End to end from a fresh clone (2026-12-08): `THREADS=4 scripts/reproduce.sh s2 2` on a new GitHub clone (steps 1-3
  run for real; step 4 reused the already extracted full-resolution land files) exited 0 with "submission ok".
  `models/s2/` (model.json, patterns.npz, templates.npz) is bitwise identical to the `models-s2` release asset, and
  the submission is bitwise identical to the submitted S2 file. Wall time 4,507 s (training 245 s; inference
  about 4,210 s with 2 parts of 4 threads on a shared machine at load 12-16); largest resident set of any process
  15.6 GB (`/usr/bin/time -l`).
