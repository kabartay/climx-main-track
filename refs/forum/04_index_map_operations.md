# Clarification thread: averaging, smoothing, bias correction of index maps (pasted by owner 2026-12-08)

Host rulings (Oscar J. Pellicer-Valero):

1. Unweighted mean of indices (official code) over several realizations from the same emulator: ALLOWED.
   Medians and weighted means: NOT allowed in the main track (latest answer, "4 days ago").
2. Temporal smoothing of index maps: NOT allowed. Per-cell bias correction of index maps: NOT allowed.
   General rule: the only operation on computed indices is aggregation across realizations (mean, main track).
   Any fitted or tuned transform of index maps is direct index prediction (bias correction, smoothing, weighted
   blending of indices from different models). Apply such operations to the DAILY FIELDS instead. Training-scenario
   indices may be used in losses, validation and model selection.
3. Repeats: a realization drawn several times (resampling with replacement) may count several times in the mean,
   provided the same draws are used for all indices and grid cells (no per-index or per-cell weights).
4. An exact reimplementation of indices_xclim.py is allowed for computing indices, but finalist checks recompute the
   indices from the daily fields with the official indices_xclim.py, so the release must be able to output the
   daily fields.
5. Per-cell summaries other than the plain mean (median; member weights computed per cell from the realizations):
   ruled out (point 1).
6. ALLOWED (Andri Amaro, 14th on LB, described): emulator predicts per cell and day the full distribution of daily
   targets (quantiles of tas/tasmax/tasmin, wet-day probability, precipitation-intensity quantiles) conditioned on
   forcings and calendar only. Realizations reuse historical training day-to-day sequences (1961-2014): each
   historical day's quantile position under the emulator's predicted distribution for that day is mapped through
   the predicted distribution for the target SSP2-4.5 day. One reference year = one realization. Indices with the
   official code, unweighted mean across realizations.
   Related: another team builds realizations from different analog years of the training scenarios (allowed).
