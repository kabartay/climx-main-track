# Competition

ClimX: Extreme-aware climate model emulation, main track (deterministic).
<https://www.kaggle.com/competitions/climx-main-track>. Sponsor: Image and Signal Processing Laboratory,
Universitat de Valencia. Prizes from ESA Phi-lab. Sources: `refs/pages/` (Kaggle pages pulled 2026-12-08),
`refs/forum/` (host posts pasted by the owner), `refs/ClimX/` (hosts' repository, shallow clone 2026-12-08).

## Timeline

| Date (UTC) | Event |
|---|---|
| 2026-09-01 | Opened |
| 2026-11-15 | Team mergers closed (one month before the deadline) |
| 2026-12-15 10:59:59 | Submissions close, leaderboard freezes, finalist checks begin |
| 2026-12-22 | Last day for top-6 reproducibility packages (grace week); later means disqualification |

Prizes: 1st EUR 1,800, 2nd EUR 1,000, 3rd EUR 500. Top three invited as co-authors of a journal paper on the
challenge. Teams up to 10.

## Task

Emulate the NorESM2-MM Earth system model: from forcings (and optionally past state) produce daily fields of
`tas`, `tasmax`, `tasmin`, `pr`, `huss`, `psl`, `sfcWind` on the native 192 x 288 grid for SSP2-4.5, 2015-2100.
Only temperature and precipitation feed the scored indices.

Training: historical 1850-2014 and SSP1-2.6, SSP3-7.0, SSP5-8.5 (2015-2100). Test: SSP2-4.5 forcings only.
Forcings: global greenhouse gases yearly (`CO2_LBC`, `CH4_LBC`, `N2O_LBC`, `CFC11eq_LBC`, `CF2CL2_LBC`), spatial
aerosols monthly (`BC_AX`, `BC_N`, `SO2`, `SO4_PR`, `OM_NI`).

## Scored targets

15 annual index maps (86 years x 192 x 288 = 4,755,456 rows, time-latitude-longitude order), computed with the
official code from the daily fields:

`TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL, Rx5day, CDD, CWD, R95p, R10mm, SDII`

Percentile-based indices (WSDI, CSDI, R95p) use thresholds from the historical 1961-1990 base period
(`DEFAULT_BASE_PERIOD` in `indices_xclim.py`, 5-day window). TXx, TNn, Rx5day are computed monthly and reduced
to yearly max/min (`format_indices` in `src/utils/indices_utils.py`).

## Metric (rnNSE.py)

Per index v and cell: valid when the population variance over the 86 years of the ground truth exceeds 1e-6.
R2 = 1 - MSE / Var_t(gt); nNSE = R2 / (2 - R2), in (-1, 1]. Cos-latitude weighted mean of nNSE over the valid
cells of each AR6 land region (46 regions, counted from the embedded mask; 27,871 land cells of 55,296; ocean is not scored), equal mean over
regions, equal mean over the 15 indices.

Consequences:

- Each cell is judged on how well its 86-year series is explained. The temporal mean scores 0, so what pays is the
  forced change over 2015-2100, not the climatology level alone (a level error enters MSE).
- One realization of weather noise has the same variance as the truth's noise: it costs MSE. The best
  deterministic answer is the expected index given the forcing, so averaging indices over many realizations pays.
- Every AR6 region counts the same, however small; small and polar regions weigh as much as large ones.
- NaN or infinite predictions are rejected.

## Rules and host rulings

- Daily fields first; indices only from those fields with the official code (an exact reimplementation is allowed
  for our own runs, but finalists' fields are rescored with `indices_xclim.py`).
- The only operation on index maps: unweighted mean over realizations, same draws for all indices and cells.
  Repeats of a realization are allowed (resampling with replacement). Medians, weighted means, per-cell weights,
  temporal smoothing, per-cell bias correction, and choosing a generator per index are NOT allowed
  (`refs/forum/03_*`, `04_*`).
- Combining generators at the field level is allowed (temperature from one, precipitation from another), with all
  indices computed from that single set of fields.
- Template years chosen per cell (settings fitted on the training scenarios), and reusing historical day-to-day
  sequences as the stochastic component through quantile mapping, are allowed (`refs/forum/03_*`, `04_*`).
- Training-scenario indices may be used in losses, validation and model selection.
- No external CMIP6 data, no models pre-trained on CMIP6. Standard open-source libraries are allowed.
- Comparing variants on the leaderboard is allowed; fitting parameters to it is not. Every parameter must be
  justifiable from the training data at the finalist checks.
- One Kaggle account per person. **One submission a day** (`kaggle competitions submission-limits
  climx-main-track`, 2026-12-08: remaining today 1, lifetime 0): at most 7 more before the deadline. Final picks:
  check the count on the submission page before the last day.
- Top 6: reproducibility package by 2026-12-15 (grace to 2026-12-22); see `refs/forum/01_*`.

## Submission

`row_id` 0..4,755,455 plus the 15 index columns, Parquet or CSV (no index column), numeric, finite. Rows by year,
then latitude ascending, then longitude ascending. `data/raw/sample_submission.parquet` is a scorable climatology
example and the definitive template. Lite (12 x 18) predictions may be nearest-neighbour upscaled to the full grid
(the starter notebook's method).

## Field on 2026-12-08

374 teams. Public leaderboard: 1st 0.12458 (KAIST CILAB, submitted 2026-10-02), then a cluster from 0.10683
(20th) to 0.11072 (2nd). Public baseline notebook title: LB 0.03368. Whether the public leaderboard uses a subset
of the years is not stated on the pages pulled; check before reading public scores as final.
