# Design log

The experiment log: every decision and measured number, failures included. Rules in
[COMPETITION.md](COMPETITION.md), data facts in [DATA.md](DATA.md), code layout in
[ARCHITECTURE.md](ARCHITECTURE.md), work in `openspec/changes/`. Numbers are labelled MEASURED (on a named set),
SUBSAMPLE, or ESTIMATED.

## 1. Problem

Produce daily temperature and precipitation fields for SSP2-4.5 (2015-2100) whose 15 annual extreme indices,
computed with the official code, match NorESM2-MM's cell by cell over time. The metric scores each cell's 86-year
series against its own temporal mean (nNSE), averaged within AR6 land regions, then over regions and indices.

Field on 2026-12-08: 374 teams, 1st 0.12458, 2nd to 20th 0.11072 to 0.10683; public baseline notebook 0.03368.
7 days and at most 7 submissions (one a day) to the deadline (2026-12-15 10:59 UTC).

## 2. What the metric rewards (reasoning, to be measured)

- The truth is one realization: forced change plus weather noise. No emulator can predict the noise, so the best
  deterministic index map is E[index | forcing] per cell and year. Top scores near 0.11 suggest the forced part
  explains little of the year-to-year variance in most cells and indices (ESTIMATED from the leaderboard, to be
  measured on the training scenarios).
- Indices are non-linear in the daily fields (thresholds, maxima, spell lengths): the index of a mean field is not
  the mean index. Realizations with realistic day-to-day variability, averaged after computing indices, estimate
  E[index] without that bias. The host allows exactly this (plain mean over realizations).
- The forced signal has to be right in level and trend per cell: a climatology level error enters MSE directly.

### Measured on SSP3-7.0 (2026-12-08, `scripts/analysis/ceiling_ssp370.py`, 368 stratified native cells)

In-sample per-cell least-squares fits of each index on the truth (not submittable; a reference for what a smooth
forced signal can explain):

| Fit | Score | FD | SU | ID | TR | GSL | TXx | TNn | WSDI | CSDI | Rx5day | CDD | CWD | R95p | SDII | R10mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear in 11-yr smoothed GMST | 0.157 | 0.250 | 0.309 | 0.234 | 0.306 | 0.079 | 0.336 | 0.240 | 0.459 | 0.028 | 0.013 | 0.014 | 0.012 | 0.030 | 0.025 | 0.021 |
| same + 2100 dummy | 0.214 | 0.293 | 0.346 | 0.278 | 0.423 | 0.635 | 0.341 | 0.246 | 0.467 | 0.029 | 0.020 | 0.021 | 0.019 | 0.036 | 0.033 | 0.028 |

- **The 2100 partial year is a large deterministic signal.** The SSP series end on 2100-12-30 (31,389 days), so
  the official code computes year 2100 from 364 days: GSL is 364 instead of 365 in every cell with a year-round
  growing season, which makes those cells valid (variance > 1e-6) and perfectly predictable; counts such as TR and
  FD drop too. An emulator that produces 364 days for 2100 and uses the exact index definitions gets this for free;
  any shortcut that predicts annual indices smoothly loses it.
- Precipitation indices are almost unpredictable from the forced signal (0.01-0.04 even in-sample): the goal there
  is to avoid negative scores (a noisy or biased prediction), not to win much.
- Temperature-threshold indices and WSDI carry the score.

## 3. Plan

| Step | OpenSpec change | Status |
|---|---|---|
| Layered codebase; official metric and index code wired in; scoring of any daily-field dataset; local validation by leaving one training scenario out (lite grid); submission writer and validator | `establish-pipeline` | not yet proposed |
| Measure the ceiling: score of the "oracle forced mean" on a held-out scenario (indices of the truth smoothed in time are not submittable, but tell how much is predictable) | in `establish-pipeline` | |
| First emulator: forced mean per cell and day of year from pattern scaling on global-mean temperature (or forcings), plus resampled weather anomalies from training years; mean of indices over N realizations | not yet proposed | |
| Full resolution: run the chosen emulator on the native grid (Kaggle kernel on the community copy of the HF data after a hash check, or a VM). Public notebooks show lite-upscaled entries near -0.46 on the leaderboard, so this is the main path, not a late step | not yet proposed | |

Validation (D1, proposed; public notebooks report all three leave-one-SSP-out folds and find validation optimistic against the leaderboard, `docs/notebooks/README.md`): train on historical + SSP1-2.6 + SSP5-8.5, validate on SSP3-7.0; and train on
historical + SSP3-7.0 + SSP5-8.5, validate on SSP1-2.6. SSP2-4.5 lies between SSP1-2.6 and SSP3-7.0 in forcing, so
the two folds bracket it. Lite grid first (fast); full-grid checks on the chosen candidates only.

## 4. Decisions

| ID | Date | Decision | Why | Evidence |
|---|---|---|---|---|
| D0 | 2026-12-08 | Repository set up like the other Kaggle entries (layers, OpenSpec, docs, gates); Apache-2.0 | Prize eligibility needs MIT or Apache-2.0 and a reproducible package | first commit |
| D1 | 2026-12-08 | Native data from the official Hugging Face release, reduced on the Mac to tas/tasmax/tasmin/pr on the 27,871 land cells (float32, bit-exact), each file checked against the HF sha256 | Lite upscaled entries score about -0.46 (public notebooks); the Mac cannot hold 200 GB but holds the land cells (about 14 GB per SSP); Kaggle CPU slots were full | `scripts/data/fetch_full.py`, `logs/fetch_full.log` |
| D2 | 2026-12-08 | Fast exact index engine (`cxe/indices/fast.py`, numba) for all realizations; the hosts' code stays the reference | Official xclim code: about 10 s per 216 cells per realization, about 20 min at native size; fast engine 1.8 s for all 15 indices on 27,871 cells x 31,389 days (4 threads), max difference 0.0 on the lite historical, SSP1-2.6, SSP3-7.0, SSP5-8.5 and on boundary cases; on 200 native SSP3-7.0 cells 0.0 for 14 indices and 1.1e-5 mm/day for SDII (float32 summation order; `scripts/analysis/fast_vs_official_native.py`). Host ruling: exact re-implementations are allowed; finalists are rescored with the official code | `tests/indices/test_fast_vs_official.py` |
| D3 | 2026-12-08 | Driver: GHG ERF (fixed AR5 coefficients) and global SO2, tau 8 and 200 years | Leave-one-SSP-out on annual GMST: RMSE 0.17 K on held-out SSP3-7.0 (noise floor 0.144 K around an 11-year mean); tau 8 beat 2 and 4 on every fold; the slow coefficient is near zero (collinear) | `scripts/analysis/driver_screen.py` |

## 5. Submissions

| # | Date | Candidate | Local validation | Public LB |
|---|---|---|---|---|
| S1 | 2026-12-08 | Hosts' climatology example (`sample_submission.parquet`), submission 59541363 | none | -0.56537 |

The hosts' published score of their climatology model on SSP2-4.5 is -0.565348 (`refs/ClimX/results_full/climatology_results.md`),
equal to S1's public score to four decimals: the public leaderboard appears to be scored on (nearly) all of the test
data, so public scores are close to final ones.
