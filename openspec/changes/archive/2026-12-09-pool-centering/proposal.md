# Finite-pool centering and rain quantile mapping

## Why

S2 sits about 0.003 below the strongest public method on the leaderboard (arsen123, stated public 0.10015, same
design). Two of that method's parts were never built here (D12 screened only the SO2 term and the fast timescale):

1. A finite-pool correction. All members of a target year reuse a limited set of template years (systematic
   counts over GMST-near years), so the member mean keeps the leftover internal variability of those years. This
   noise does not shrink with more members, which fits 512 members adding only +0.0002. Removing part of the pool's
   mean departure from its forced statistics should lower the error of the member-mean indices.
2. Rain quantile-delta mapping: wet-day quantiles that change with GMST at different rates, instead of one ratio
   of monthly means for every rain day.

## What Changes

- `EmulatorConfig.center` (default 0, so S2 is unchanged): per target year, variable, cell and month, the
  count-weighted mean of the shifted templates' monthly departure from the target's forced statistic (monthly mean
  for temperatures, log monthly mean for rain) over the GMST-analog members; `center` times that departure,
  interpolated to days, is removed from those members (subtracted for temperatures, divided out for rain).
  Same-calendar-year members are excluded from both the estimate and the correction, because they share the test
  run's early internal state on purpose. A daily-field operation, allowed by the host rulings.
- `--center` on `scripts/validate.py`, `scripts/train.py` (saved in the model settings) and used by
  `scripts/predict.py`.
- Rain quantile-delta mapping only if centering leaves time before 2026-12-13.
- Screen with D12's proxy and rule, fixed before any result: 256 members, scale 0.6, seed 0, 368 cells.
  Variants: `--center 0.5`, `--center 1.0`. Adoption: proxy mean (SSP1-2.6 and SSP3-7.0 folds with `--driver-all`)
  above the S2 baseline 0.1115 by more than 0.002, and the standard three-fold mean at least 0.1366. The adopted
  value is then confirmed on a second cell draw (`--per-region 16`) against S2 on the same draw (must not be lower).
  If both values pass, the larger proxy gain wins.

## Non-goals

- No choice by leaderboard score; the rule above does not change after results.
- No GPU, no cloud.

## Falsified by

No `center` value meeting the rule: S2 stays the only final.

## Cost

About 4 minutes per proxy variant, 6 per standard three folds on the local CPU; one full training and inference
(about 2 to 3 hours at 2 to 3 processes) and one submission for an adopted variant.
