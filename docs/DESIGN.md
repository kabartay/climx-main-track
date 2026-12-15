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
- The in-sample ceiling is not reachable: fitted out of sample (on the other two SSPs) the same index-level model scores 0.172 on SSP3-7.0, below the emulator's 0.182 (D10).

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
| D4 | 2026-12-08 | Validation protocol: `scripts/screen.sh` runs leave-one-SSP-out on 368 stratified native land cells (8 per AR6 region, seed 12345), official-equivalent indices, region nNSE; driver and patterns fitted without the held-out SSP. Seed-to-seed spread of the mean: 0.0003 (64 members, seeds 0 and 1), so differences above 0.002 are real | Fast (about 1 min per fold at 256 members) and on the native grid | `runs/validate/*.json` |
| D5 | 2026-12-08 | ADOPTED v1 analog emulator with 256 members, analog scale 0.6 K, same-year share 0.6 decaying over 1.5 years, std scaling, patterns on [1, forced GMST] | Folds 126 / 370 / 585 / mean: 64 members 0.0092 / 0.1761 / 0.2179 / 0.1344; 128: 0.1362; 256 (scale 0.6): 0.0149 / 0.1817 / 0.2191 / 0.1386; 512: 0.1388 (saturated). Scale 0.15: 0.1270, 0.6: 0.1355, 1.0 (256): 0.1371 | `logs/screen_*.txt` |
| D6 | 2026-12-08 | REJECTED (64 or 256 members): no std scaling 0.1335; no same-year members 0.1334 (256: 0.1374); global SO2 pattern term 0.1326; quadratic GMST 0.1311; patterns fitted on SSP years only 0.1378; adding historical 1850-1931 0.1383; longer same-year persistence (share 0.8 decay 5: 0.1355, decay 10: 0.1308; share 1 decay 20: 0.1121); regional AR6-mean SO2 or SO4 pattern term (SSP3-7.0 fold, 64 members: 0.169 vs 0.178) | Each is below the reference or within noise | same |
| D7 | 2026-12-08 | Where the loss is (SSP3-7.0 fold, 256 members, 0.1817): replacing each cell's predicted 86-year mean by the truth's gives 0.1970, its linear trend 0.1915, both 0.2075. Part of that "oracle" gain is the truth run's own slow internal variability, which no emulator can predict. The driver only matters when extrapolating: a driver fitted on all runs (diagnostic) lifts the SSP1-2.6 fold from 0.009 to 0.036 and leaves the others unchanged | Guides the next work: per-cell level and trend, not members or analog settings | `scripts/analysis` and the `diag*` runs |
| D8 | 2026-12-08 | REJECTED bracket interpolation of the forced GMST (`--bracket`, `bracket_gmst`: driver predictions set the weight between the two bracketing training SSPs, applied to their 11-year-mean simulated GMST) | SSP3-7.0 fold, 256 members: 0.1791 vs 0.1817, every temperature index lower, although the GMST RMSE was lower in D3's screen. The patterns are fitted on the driver's GMST of the training runs, so feeding the target a differently defined GMST adds a mismatch that outweighs the smaller end bias. Only this fold has a bracket, so it is the only evidence | `logs/validate_d8_bracket_ssp370.log` |
| D9 | 2026-12-08 | Per-cell level and trend: no cheap gain found; D7's pointer is revised | (1) The level and trend errors are systematic, not the truth run's noise: residuals truth minus prediction are white (decadal block means carry no extra variance), yet the squared per-cell mean error is 2-5x its white-noise expectation for temperature indices on the SSP3-7.0 fold (5-25x on SSP1-2.6, driver extrapolation; up to 12x for FD on SSP5-8.5) and about 2.7x for the precipitation indices (`scripts/analysis/noise_vs_bias.py`). (2) The same holds for the monthly-mean fields, so the index errors come from the forced per-cell mean, not from the daily transform (`scripts/analysis/pattern_screen.py`, annual mean of monthly statistics, error over truth variance). On SSP3-7.0 the base pattern [1, GMST] gives tas 0.294, tasmin 0.296, pr 1.010; an oracle pattern that also fits the held-out SSP gives 0.285, 0.284, 0.985: the GMST-linear pattern is close to its own limit when interpolating. (3) Extra per-cell predictors do not help on any fold: a slow GMST term (tau 20 or 50 y) worsens SSP1-2.6 and SSP5-8.5 (tas 1.308 to 1.379, 0.217 to 0.221) and is flat on SSP3-7.0; the filtered regional AR6 SO2 (SO4_PR is SO2 / 39 in the forcing files, so the same test) or BC worsens SSP3-7.0 (pr 1.010 to 1.059) and SSP5-8.5 (tas 0.217 to 0.226) and helps SSP1-2.6 by 0.012; fitting on SSP years only is flat. What stays is a scenario-specific regional offset that neither GMST nor regional aerosol explains | `scripts/analysis/noise_vs_bias.py`, `scripts/analysis/pattern_screen.py` |
| D10 | 2026-12-08 | Headroom check: the per-cell patterns are not the limit, and the in-sample ceiling overstates what is reachable; option 3 (intensity-dependent rain scaling) and option 4 (temperature quantile mapping) are not pursued | (1) Oracle patterns (`validate.py --oracle-fit`: monthly mean and log-std patterns fitted with the held-out SSP3-7.0 run too, the template pool unchanged, so the draws are identical): 0.1828 vs 0.1817, +0.0011, at most +0.002 on any index, precipitation indices still -0.010 to +0.007. (2) Out-of-sample index-level reference (`scripts/analysis/ceiling_oos.py`: per-cell index = a + b GMST + 2100 dummy, fitted on the other two SSPs' truth indices; not submittable): SSP1-2.6 / SSP3-7.0 / SSP5-8.5 = -0.0012 / 0.1721 / 0.2088 with the driver's GMST, 0.0353 / 0.1734 / 0.2091 with the simulated smoothed GMST. The emulator (0.0149 / 0.1817 / 0.2191) beats it on every fold. Precipitation indices are at -0.02 to +0.01 in that reference too, so there is no forced precipitation signal at cell level left to capture; the gap to the in-sample 0.214 is in-sample fitting of the truth run's own variability | `runs/validate/d10_oracle__ssp370.json`, `scripts/analysis/ceiling_oos.py` |
| D11 | 2026-12-09 | Validation-to-leaderboard gap (CV 0.1386, public 0.09714) is the scenario's weaker forced signal, not a validation failure; no new variant, S2 stays the candidate | `scripts/analysis/scenario_signal.py` on the S2 configuration re-run as tag `s2cfg` (fold scores identical to S2: 0.0149 / 0.1817 / 0.2191). Per index and cell, S = temporal variance of the member-mean prediction, N = truth variance around a cubic in time, E = MSE - N. Signal-limited score (R^2 = S / (S + N), official aggregation, 368 cells): SSP1-2.6 / SSP3-7.0 / SSP5-8.5 = 0.0674 / 0.1769 / 0.2297, so the emulator is at its signal limit on SSP3-7.0 and SSP5-8.5 and 0.052 below it on SSP1-2.6. SSP2-4.5 from the S2 file at the same cells: forced variance about 0.35 to 0.40 of SSP3-7.0's for most temperature indices (median cell ratio), signal-limited 0.1021, and 0.0940 with the mean SSP1-2.6 / SSP3-7.0 error added; public 0.09714 lies between. Headroom inside S2's own forced signal is about 0.005. Limits: 368 cells, not the full grid; S for SSP2-4.5 is S2's own prediction (the inputs carry no SSP2-4.5 GMST), so an under-dispersed forced response would not show; the cubic noise model fails for GSL (signal-limited 0.22 to 0.31 against actual 0.53 to 0.62). Scores above about 0.102 (leader 0.12458) need more forced signal than S2 predicts or something S2 does not model; neither can be identified without SSP2-4.5 truth, and nothing is fitted to the leaderboard | `runs/validate/s2cfg__*.json`, `scripts/analysis/scenario_signal.py` |
| D12 | 2026-12-09 | SSP2-4.5 proxy screen (OpenSpec `ssp245-proxy-screen`, criterion fixed before any run): no variant adopted, S2 stays the candidate, no new submission from this screen | Proxy = mean of the SSP1-2.6 and SSP3-7.0 folds with the driver fitted on all runs (`--driver-all`), because SSP2-4.5's driver interpolates; adopt only above the baseline by more than 0.002 and with the standard three-fold mean at least 0.1366 | 256 members, scale 0.6, seed 0, 368 cells. Proxy (SSP1-2.6 / SSP3-7.0 / mean): S2 baseline `d12_base` 0.0413 / 0.1816 / 0.1115; `--so2` 0.0282 / 0.1811 / 0.1047 (-0.0068); `--aer-region SO2` 0.0328 / 0.1728 / 0.1028 (-0.0087); `--tau-fast 5` 0.0422 / 0.1815 / 0.1119 (+0.0004, below the 0.002 bar). SSP3-7.0 hardly moves with the driver fitted on all runs (0.1817 standard), SSP1-2.6 rises from 0.0149 to 0.0413: that fold's deficit is driver extrapolation, which SSP2-4.5 does not have. Rain quantile-delta mapping not built: `noise_vs_bias.py s2cfg` puts the rain-index level error at 2 to 3 times its noise expectation but only 2 to 3 % of the rain-index SSE, so removing it entirely adds about +0.002 to the score at most (six rain indices at nNSE about -0.015 to about 0), no more than the adoption bar. Runs: `runs/validate/d12_*__{ssp126,ssp370}.json`, logs `logs/validate_d12_*` |
| D13 | 2026-12-09 | Finite-pool centering (OpenSpec `pool-centering`, rule fixed before results, D12's proxy): not adopted, S2 stays the only final. Removing the analog members' mean monthly departure from the forced statistics lowers the score, monotonically in the fraction removed: the near-GMST template years carry forced change the linear patterns miss, so their departure is signal, not pool noise. Rain quantile-delta mapping not built: D12 caps its gain at about +0.002, which cannot pass the 0.002 bar | 256 members, scale 0.6, seed 0, 368 cells, `--driver-all`. Proxy (SSP1-2.6 / SSP3-7.0 / mean): `d13_c0` 0.0413 / 0.1816 / 0.1115 (identical to `d12_base`, so center 0 reproduces S2); `d13_c05` 0.0367 / 0.1800 / 0.1083 (-0.0032); `d13_c10` 0.0254 / 0.1701 / 0.0977 (-0.0138; SSP3-7.0 per index: every temperature index except GSL drops, ID -0.038, TXx -0.037). These runs interpolate the monthly correction between mid-months, which removes about 65 % of the departure at center 1; the code now uses mean-preserving weights (exact removal), a stronger correction in the direction that loses, so it was not rerun. `--center` stays in `validate.py`, `train.py` and `Settings` with default 0 | `runs/validate/d13_*`, logs `logs/validate_d13_*`, `tests/test_pool_centering.py` |
| D14 | 2026-12-10 | Second final candidate S3 (owner: two finals allowed, only one candidate): S2 with 512 members, fast driver timescale 5 years, seed 1. Chosen as a hedge with different template draws and the only two settings that were neutral or slightly positive before (D12 `--tau-fast 5` +0.0004 on the proxy, 512 members +0.0002); bar: proxy not below S2 and standard three-fold mean at least 0.1366 | Standard folds (`s3c`): 0.0089 / 0.1818 / 0.2194, mean 0.1367 (S2 0.1386; the loss is the SSP1-2.6 fold, which extrapolates the driver and SSP2-4.5 does not). Proxy (`s3c_proxy`, `--driver-all`): 0.0426 / 0.1817, mean 0.1121 (S2 0.1115). Passes; trained as `models/s3` (`scripts/train.py --tag s3 --members 512 --tau-fast 5 --seed 1`) | `runs/validate/s3c*`, logs `logs/validate_s3c*` |

## 5. Submissions

| # | Date | Candidate | Local validation | Public LB |
|---|---|---|---|---|
| S1 | 2026-12-08 | Hosts' climatology example (`sample_submission.parquet`), submission 59541363 | none | -0.56537 |
| S2 | 2026-12-09, submission 59572550 | Analog emulator D7: 256 members, scale 0.6 K, same-year share 0.6 / decay 1.5 y, std scaling, tau 8/200 y; `scripts/predict.py --members 256 --scale 0.6 --chunk 1000 --tag s2_m256_sc06` (3 parts, ~2,600 s each; pre-package command at a4f5f5e, packaged equivalent `scripts/train.py --tag s2` + `scripts/predict.py --model s2`, chunks identical) | 0.1386 (126 0.0149 / 370 0.1817 / 585 0.2191) | 0.09714 |
| S3 | 2026-12-10, submission 59670461 | Second final (D14): S2 with 512 members, fast driver timescale 5 y, seed 1; `scripts/train.py --tag s3 --members 512 --tau-fast 5 --seed 1` (Mac, 2026-12-10), `scripts/predict.py --model s3` in 14 parts x 4 threads on a Brev n2d-standard-64 (data from Hugging Face on the instance; 31 min; owner go, cap USD 50, about USD 4.5); the pool check in `predict.py` now allows 1e-9 K of cross-platform rounding (5.7e-14 K measured) | 0.1367 (126 0.0089 / 370 0.1818 / 585 0.2194); proxy 0.1121 | 0.09765 (rank 169/408 on 2026-12-10); private 0.09765 |

The hosts' published score of their climatology model on SSP2-4.5 is -0.565348 (`refs/ClimX/results_full/climatology_results.md`),
equal to S1's public score to four decimals: the public leaderboard appears to be scored on (nearly) all of the test
data, so public scores are close to final ones.

Final (2026-12-15, after the deadline): private scores equal public scores for S1, S2 and S3. Best final S3
0.09765, rank 212 of 475 teams (1st 0.12458, 30th 0.10683). The signal-limited score of about 0.102 on SSP2-4.5
(D11) stayed below the top-30 score.

S2 on the public leaderboard (2026-12-09 00:07 UTC): 0.09714, rank 163 of 383 teams. Scores at other ranks at that
time: 1st 0.12458, 6th 0.10809, 30th 0.10604, 100th 0.10173. The public score is 0.041 below the leave-one-SSP-out
mean (0.1386) and inside the range of the folds (0.0149 to 0.2191); SSP2-4.5 sits between SSP1-2.6, where the
emulator barely beats climatology, and SSP3-7.0. No setting is changed because of this score (hyperparameters are
never fitted to the leaderboard).
