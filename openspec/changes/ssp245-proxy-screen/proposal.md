# SSP2-4.5 proxy screen

## Why

S2 scores 0.09714 on the public leaderboard against a leave-one-SSP-out mean of 0.1386 (D11). The gap is SSP2-4.5's
weaker forced signal, and the standard protocol mixes in the SSP1-2.6 fold's driver-extrapolation error, which does
not occur for SSP2-4.5 (its forcing lies inside the training range; D7). Variants were chosen on a mean that is
partly irrelevant to the test scenario, so a variant that helps SSP2-4.5 could have been rejected.

## What Changes

- A proxy criterion fixed before any result: the mean of the SSP1-2.6 and SSP3-7.0 folds (the two that bracket
  SSP2-4.5 in forcing) with the driver fitted on all runs (`--driver-all`, as SSP2-4.5's driver interpolates). The
  patterns and the template pool still exclude the held-out run.
- Screen structural variants under it, one at a time, 256 members, scale 0.6, seed 0: SO2 pattern term (`--so2`),
  regional SO2 term (`--aer-region SO2`), fast timescale 5 years (`--tau-fast 5`); rain quantile-delta mapping only
  if one of these leaves time.
- Adoption rule: proxy mean above the S2 baseline by more than 0.002 (D4's noise level) and the standard three-fold
  mean not lower than 0.1386 - 0.002. A winner is trained, predicted on the full grid and submitted once.

## Non-goals

- No choice between variants by leaderboard score; no change of the rule after results are seen.
- No GPU, no cloud: each fold takes about 2 minutes on the local CPU.

## Falsified by

No variant meeting the adoption rule: S2 stays the final candidate.

## Cost

Local CPU: about 4 minutes per variant on the proxy, 6 on the standard folds; one full inference (about 1 hour) and
one submission per adopted variant.
