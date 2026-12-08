# Public notebooks: synthesis (2026-12-08)

18 public notebooks pulled 2026-12-08 (`refs/notebook_list.txt`, `scripts/pull_notebooks.sh`), read as text only.
Details per notebook: [public_notebooks_A.md](public_notebooks_A.md), [public_notebooks_B.md](public_notebooks_B.md).
No notebook has stored cell outputs: every score below is the author's own text (title, markdown, embedded JSON),
not verified.

## What the evidence says

1. **Native resolution is mandatory.** Lite 12 x 18 predictions upscaled to the full grid score about -0.46 on the
   leaderboard (honghanhhh markdown; masakane and maverickss26 about -0.45) while scoring about +0.2 locally on
   the lite grid. Native per-cell pattern-scaling coefficients: 0.0379 to 0.1108 at 8 members on a 368-cell
   SSP3-7.0 sample (arsen123).
2. **The strongest public method** (arsen123, "Native GMST Analog Emulator", stated public 0.10015): an ERF-style
   global-mean temperature model (5-year and 200-year timescales plus an SO2 term); per-cell, per-month mean and
   log-std pattern scaling on the native grid; daily weather from analog days (same-year training-SSP days early,
   nearest-GMST years later); quantile-delta mapping for rain; 160 realizations; indices averaged. Stated
   leave-one-SSP-out: SSP1-2.6 0.036, SSP3-7.0 0.180, SSP5-8.5 0.217.
3. **Members help:** 8 / 24 / 53 members give 0.1108 / 0.1326 / 0.1445 on the arsen123 SSP3-7.0 sample.
4. **Validation is optimistic.** maverickss26's engine: held-out SSP3-7.0 0.1817 (64 members), leaderboard 0.03070
   (franciscoangulo audit, embedded history). The gap is unexplained; SSP3-7.0 is an easier fold than SSP1-2.6,
   and SSP2-4.5 sits between them. Report all three folds and watch the SSP1-2.6 fold.
5. **Index-code traps:** several NumPy re-implementations count CWD with `pr >= 1` where the official code uses
   `> 1` (franciscoangulo audit). Our final path uses the official code; any fast re-implementation must match it
   on real fields, including boundary values.
6. **Rule breakers to ignore:** obstacledeveloper "Rank 1" and "Anything" (index-space blends), avikdas567
   PINN-Clim (random tensors, hand offsets), chaitanyajamble (index-space anchoring, polynomial index trends).
7. **Data:** vikramtiwari's "truth extractor" computes indices of the training scenarios at 192 x 288 from the
   community full-resolution dataset; no SSP2-4.5 truth is involved (no leak).

## What we take (credited in each proposal)

- Reference architecture: arsen123's native GMST-analog emulator (I2, I4 in `docs/IDEAS.md`).
- Quantile (PIT) template mapping with GMST-matched templates shared across cells and variables (maverickss26,
  rishabhbafnaiiitd), precipitation shape morphing and a temperature variance response (arsen123).
- Dry-day depth coordinate for CDD/CWD, tail-width extrapolation (rishabhbafnaiiitd kickstart).
- Exponential tilting and stratified resampling of analog years, on daily fields only ("anything").
- Engineering: latitude-band streaming with checkpoints, int16 temperature and float16 precipitation caches,
  stratified 8-cells-per-region validation sampling for fast screens.
