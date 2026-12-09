# Ideas

Ranked by expected gain per hour. Status: OPEN, IN PROGRESS, ADOPTED (decision ID), REJECTED (decision ID).
Public-notebook lessons are summarised in `docs/notebooks/`; credit the source of every borrowed idea.

| # | Idea | Why it might pay | Status |
|---|---|---|---|
| I1 | Many realizations, indices averaged (plain mean) | Estimates E[index given forcing]; removes the noise term of one draw from MSE | OPEN |
| I2 | Forced signal by pattern scaling: per cell and day of year, mean and spread of tas/tasmax/tasmin and pr as functions of global-mean temperature (and aerosol forcing) fitted on all training scenarios | Simple, robust across scenarios; SSP2-4.5 lies inside the training range | OPEN |
| I3 | Weather from training data: add historical or scenario anomaly sequences (detrended) to the forced mean, or quantile-map historical days through the predicted distribution (allowed, host ruling in `refs/forum/04_*`) | Realistic spells, extremes and wet/dry sequences that indices such as WSDI, CDD, CWD and Rx5day need | OPEN |
| I4 | Analog years: for each target year pick training years with the nearest forcing state (global-mean temperature) and reuse their daily fields, per cell if useful (allowed, `refs/forum/03_*`) | Keeps the joint daily structure of the model's own output; no distribution model needed | OPEN |
| I5 | Native resolution instead of nearest-upscaled lite predictions | Public notebooks: lite upscaled about -0.46 on the leaderboard; native per-cell coefficients 0.0379 to 0.1108 on an SSP3-7.0 sample (arsen123, `docs/notebooks/README.md`). Mandatory, not optional | OPEN, top priority |
| I6 | Field-level combination: temperature from one generator, precipitation from another (allowed) | Each variable gets its best generator | OPEN |
| I7 | Reference: arsen123's native GMST-analog emulator (two-timescale ERF GMST + SO2, per-cell monthly mean and log-std scaling, analog days, rain quantile-delta mapping, 160 members) | Strongest public method, stated public 0.10015 | OPEN |
| I8 | PIT template mapping with GMST-matched templates shared across cells and variables; rain shape morphing; temperature variance response | Stated +0.007 (rain shape) and +0.008 (variance) on arsen123's SSP3-7.0 sample | Partly tested: finite-pool centering lowers the score (D13); rain mapping capped at +0.002 (D12) |
| I9 | Dry-day depth coordinate for CDD/CWD; tail-width extrapolation beyond outer quantiles (rishabhbafnaiiitd) | Targets the spell and tail indices | OPEN |
| I10 | Exponential tilting + stratified resampling of analog years (daily fields only) | Lower variance at a fixed member count | OPEN |
