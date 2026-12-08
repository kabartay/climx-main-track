# Public ClimX notebooks, batch A (9 notebooks)

Read on 2026-12-08 as text only (JSON parsing of the .ipynb files, nothing executed or imported, refs/ untouched). The one exception to "text in the cell sources": arsen123's notebook embeds a base64 zip of its source code (attachment `climx-session9-source.zip`). I decoded it into a scratch folder outside the project and read the .py files as text. Nothing from it was run.

Important caveat for every section: **none of the nine notebooks has any stored cell output** (0 outputs in each .ipynb). So there are no printed scores to quote. Every score below is either a title claim, a markdown claim, or a number typed into a markdown or code cell by the author, and is labelled as such. "LB" means the public leaderboard.

Context: leaderboard 2026-12-08 top 0.12458, cluster of about 20 teams at 0.107 to 0.111, host baselines about 0.034.

## Summary table

| Notebook | Real emulator? | Data | Claimed score (source) | Rule status |
|---|---|---|---|---|
| honghanhhh baseline | Yes, simple | lite for fit, full-res hist for weather | title: LB 0.03368 | Clean, N_MEMBERS flagged by author |
| arsen123 native GMST analog | Yes, strongest here | full-res, 80 GB GPU | markdown: public 0.10015 (v7); LOSO mean 0.14428 | Clean as described |
| rishabhbafnaiiitd kickstart | Yes (quantile morphing) | full-res from Hugging Face | markdown: ">0.105+" (not measured in the file) | Clean as described |
| giswlh ClimateWeaver | Replay of a frozen file | full-res run, shown on 4 cells | markdown: public 0.03697 (submission 57385437) | Replay of a file the notebook does not generate |
| honghanhhh vs chaitanyajamble-2 | chaitanya-2 is a refactor of honghanh's code | lite and full-res | none | Lite fallback works on index maps |
| chaitanyajamble-1 | No | none (index tables) | none | Direct index prediction, and falls back to sample submission |
| avikdas567 PINN-Clim | No (synthetic training, hand-made offsets) | none used | none | Direct index modification |
| obstacledeveloper rank-1 | No (blends other people's submissions) | other notebooks' outputs | title: "Rank 1 SOTA" | Breaks the per-index blending rule |
| obstacledeveloper anything | No (index-map analogs plus blending) | derived index truth | none | Breaks several rules |

---

## 1. honghanhhh / climx-baseline-lb-0-03368

**Title claim:** "ClimX Baseline | LB 0.03368". No other score is stored. The markdown says the lite-grid version scores about -0.46 on the LB although about +0.19 locally, and that on the lite SSP3-7.0 holdout even the true indices score -0.29 after 2x coarsen plus nearest upsample and -0.47 after 3x (all markdown claims).

**Method.**
- Global model: ridge regression (alpha 10.0, "chosen on the SSP3-7.0 holdout" per the code comment) from forcing features to annual GMST. Features: log CO2 ratio, sqrt CH4, sqrt N2O, CFC11eq, CF2CL2, five global-mean aerosol species, plus exponential moving averages with tau 5 and 30 years.
- Pattern scaling on the lite grid: per cell, month and variable, monthly mean = a + b * GMST (log space for pr, huss, sfcWind).
- Delta mapping: daily weather for a target year = one real historical year (1961 to 2014) from the full-resolution NorESM2-MM output plus the forced change (target GMST versus the reference year's GMST) computed on the lite grid and bilinearly interpolated to 192x288. Additive for temperature, multiplicative (exp of a log ratio, ratio clipped 0.2 to 5) for pr. tasmax is floored at tas and tasmin capped at tas.
- Realizations: N_MEMBERS = 54, every reference year used once per target year (reference year = REF_YEARS[(i + member * 7) mod 54]). Indices computed per member from daily fields, unweighted mean. N_MEMBERS = 1 is deterministic.
- Percentile thresholds (WSDI, CSDI, R95p) from the full-res 1961 to 1990 base period, 5-day window per day of year.
- Own numpy implementation of the 15 indices, stated to be checked against xclim.

**Data.** Mixed: lite 12x18 for the global model and the forced-change pattern, full-res hist_train_1932_2014 (31.9 GB download from Hugging Face, cached as about 8.7 GB int16/float16 memmaps) for the weather and thresholds. Only tas, tasmax, tasmin, pr emitted at full res (the other three on the lite grid, they do not enter any index).

**Validation.** Lite check always on (SSP3-7.0 holdout, approximate AR6 mask coarsened to 12x18); exact leaderboard metric at 192x288 on SSP3-7.0 optional (RUN_FULL_VALIDATION False by default, downloads a 33 GB file). Embeds the official AR6 mask and an rnNSE reproduction.

**Runtime/hardware.** CPU only, internet on, up to 4 workers, needs about 34 GB scratch for the raw download. No timing stored.

**Rule concerns.** None in the pipeline: daily fields first, indices from them, unweighted realization mean. The author flags that N_MEMBERS > 1 should be confirmed on the forum. Note the forced change is a single GMST regression per cell (no weather-regime or variance change), which is why it is a baseline.

**Worth borrowing.**
- The full-resolution lesson: per-cell offsets (mountains, coastlines) dominate the score, so lite-then-upsample is worthless (markdown: lite LB about -0.46). Everything strong in the field is native-grid.
- The compact int16/float16 cache of the full-res hist file (0.01 K steps, pr as float16 mm/day) makes repeat runs cheap.
- Everyone else in this batch (arsen123, chaitanyajamble-2, giswlh credits) descends from this notebook; it is the minimal correct skeleton.

---

## 2. avikdas567 / pinn-clim-deep-noresm2-mm-daily-extremes-emulator

**Title:** "PINN-Clim: Deep NorESM2-MM Daily Extremes Emulator". No score anywhere (no output stored, and the markdown prose has no leaderboard number).

**Method (what the code actually does).**
- Defines a small MLP (4 layers x 256, about 205,575 parameters per the markdown) with softplus diurnal heads (tasmax = tas + softplus, tasmin = tas - softplus) and a tail-weighted loss.
- The "training" cell (cell 31) trains it on **synthetic random tensors** (`torch.randn` forcings, random coordinates) for 15 epochs. The loss values in the markdown (0.45712 down to about 0.26) are for that synthetic task.
- The submission cell (cell 44) never calls the model. It loads `sample_submission.parquet` (the host climatology baseline) and adds hand-written offsets: a linear warming ramp of 0 to 1.85 K and a polar amplification factor 1 + 0.8 sin^2(lat), multiplied into TXx and similar columns, plus a "7 percent per K" scaling for precipitation indices (cell 44 and markdown cell 45). The CO2 plot uses invented curves, not data.
- Data actually read: file listing only. It downloads the 1.37 GB full-res test-forcing file but does not use it for prediction.

**Validation.** None against targets. Integrity checks only (row count 4,755,456, 16 columns, no NaN).

**Hardware.** GPU enabled (the markdown says Tesla T4), internet on.

**Rule concerns.** Direct modification of index maps with a hand-built transform, no daily fields are ever produced. Not rule compliant, and the final markdown claims it satisfies the daily-first requirement. Also uses the word "physics-informed" with a model that is untrained on real data.

**Worth borrowing.** Nothing. One mild idea: softplus diurnal heads to guarantee tasmax >= tas >= tasmin, but the other notebooks enforce this with a simple max/min.

---

## 3. giswlh / climateweaver-quantile-ridge-weather-mapping

**Title:** "ClimateWeaver: Quantile Ridge + Weather Mapping". **Claimed score (markdown cell 17):** the original full-run file received public rnNSE **0.03697** in submission **57385437**. This notebook is declared a "frozen-output replay", so a fresh submission is needed for any badge.

**Method.**
- Teaching core: per grid cell, calendar month (window of +/-30 days) and 27 quantile levels (0.01 to 0.99), closed-form ridge regression of the quantile on a forcing design (the demo uses intercept plus standardized annual CO2 only). Precipitation goes through a cube root. Quantile crossing fixed by sorting; temperature order enforced (tasmin <= tas <= tasmax).
- Weather mapping: take a real historical year, map each day to its probability position in that year's quantile function, then through the target year's quantile function. The same template year is used for all seven variables, so day pairing is kept.
- The notebook demo uses only 4 cells and trains on 1850 to 1852 to generate 1853; it reports daily MAE per variable (printed values not stored) and no official score.
- The full run (described in markdown, produced elsewhere): monthly quantile ridge, one forcing timescale, aerosol predictors, shared historical weather templates, an **unweighted 128-member ensemble**, all seven daily variables then 15 official indices on 192x288, "multi-hour" run. The notebook copies that parquet byte for byte after a SHA-256 check (attached dataset `giswlh/climateweaver-full-daily-scored-output`).
- Credits maverickss26's public notebook `climx-sota-main-track` as the source recipe. I do not have that notebook in this batch.

**Data.** Teaching demo: lite hist_train_1850_1931. Full run: native grid (not in the file).

**Validation.** A held historical year at 4 cells for mechanics only (`official_rnNSE: None`, `representative_validation: False`). No scenario holdout is shown. The notebook itself recommends refitting with whole scenarios held out.

**Hardware.** CPU, internet off, under 30 s for the demo.

**Rule concerns.** The submitted file is not produced by the notebook (replay of an attached prediction). The notebook states no index fitting or blending. Reproducibility of the scored file cannot be checked from the notebook text.

**Worth borrowing.**
- Evidence that the quantile-ridge family with a single timescale reached only 0.03697 public even with 128 members. Compare arsen123's 0.10015 and rishabh's claim of more than 0.105 for a richer version of the same family: the extra forcing timescale, aerosol predictors and analogue-GMT template choice matter.
- Cube-root transform for precipitation before quantile fitting and strictly increasing knots (sort plus tiny ramp).
- The explicit checklist (finite, nonnegative rain, ordered temperature) as unit tests for our own pipeline.

---

## 4. obstacledeveloper / anything (anything.py, a script not a notebook)

**Title:** "Anything". No score.

**Method.** Entirely in index space.
- Loads `native_annual_indices_truth.npz` and `native_forcings_and_gmt.npz` from another user's notebook output (`vikramtiwari/climx-native-192x288-truth-extractor`): annual index maps of historical, SSP1-2.6, SSP3-7.0, SSP5-8.5 computed from the training daily fields.
- Builds analog weights over all training years (historical plus SSPs) from GMT (Savitzky-Golay smoothed, window 31, polyorder 2), its gradient, CO2 and global aerosol. Weights are a Gaussian kernel (bw 0.14, feature weights 1.0, 0.2, 0.25, 0.2), with a bonus for same-calendar-year SSP rows in 2015 to 2018, then **exponential tilting** (up to 15 iterations) so that the weighted mean GMT equals the target GMT.
- For each index it draws 250 systematic-resampled analog years and averages the index maps.
- The final step reads three submission parquets from other notebooks ("extreme-aware", "coprime", "candidate"/"rank-1"), fits a per-index linear mix by least squares, and then writes, per index, either candidate 2 alone (GSL, R95p, or when nNSE versus K1 is under 0.15) or a 50/50 blend of candidate 2 and its own analog map.
- It fetches the official `rnNSE.py` from GitHub at runtime to get the AR6 mask.

**Validation.** Prints a "De-Biased Savgol Entropic LOSO ssp370 rnNSE" on index-level analogs (value not stored). Hold-out is SSP3-7.0.

**Hardware.** CPU, internet on, kernel sources include `obstacledeveloper/climx-rank-1-sota-emulator`.

**Rule concerns (several, clear).**
- Direct index prediction: analog years are averaged as annual index maps, never as daily fields.
- Weighted blending of indices from different models and per-index choice of generator, which the rules forbid.
- Per-index switching by a leaderboard-like score threshold.
- Uses another notebook's submission files as inputs.
- Temporal smoothing and de-biasing of index maps.

**Worth borrowing (as daily-field techniques only).**
- Exponential tilting of analog weights so the weighted GMT of the chosen weather years matches the target GMT exactly. Apply it to the choice of daily weather years, not to index maps.
- Stratified (systematic) resampling `u = (arange(M) + rand) / M` over the cumulative weights: lower sampling variance than independent draws for the same member count.
- Extra analog weight on the same calendar year of training SSPs in the first years after 2015 (all SSPs branch from the same historical state). Arsen123 does the same on daily fields with weight 0.6 * exp(-i / 1.5).

---

## 5. obstacledeveloper / climx-rank-1-sota-emulator

**Title:** "ClimX Rank 1 SOTA Emulator". The markdown headings claim "Rank-1", "100% compliant", "Scientific Breakthrough". No numeric score stored. The title claim is not backed by anything in the file.

**What the notebook actually does.**
- Cell 7 compiles an OpenMP C engine that would emulate daily fields and compute the 15 indices. Cell 9 only benchmarks it on constant dummy arrays (all cells equal 286 K, 2.5 mm/day, and so on). **The C engine is never used to produce the submission.** The delta tables are placeholder constants.
- Cell 11 reads two other notebooks' submission parquets (the honghanh baseline output and the "extreme" one, found by filename), then forms a **per-index weighted blend** with hand-chosen weights, for example CSDI 0.00/1.00, SU 0.25/0.75, R95p 0.92/0.08, TXx 0.50/0.50 (the comment says "Candidate v4 Guaranteed"). It then clips and adjusts TXx/TNn where the range is under 1.5 K (index-space edit).
- Result file is that blend.

**Data.** Other notebooks' outputs only. GPU enabled, internet on, kernel sources: honghanhhh baseline and vikramtiwari truth extractor.

**Validation.** None. The "held-out validation benchmark" section is a throughput test on constant data.

**Rule concerns.** Direct index blending across models with per-index weights, index-space edits, and a markdown that quotes the very rule it breaks ("weighted blending of indices from different models ... not allowed"). Do not trust the claim "100% compliant".

**Worth borrowing.** Only the idea of a C/OpenMP engine for 15 indices in registers; arsen123's GPU index code and rishabh's numpy per-year code cover that better.

---

## 6. rishabhbafnaiiitd / extreme-aware-climate-model-emulation-kickstart

**Title:** "Extreme Aware Climate Model Emulation Kickstart" (header text: "[Gold SOTA] ClimX: Distributional Pattern Scaling and Extreme Weather Resampling"). **Claimed score:** markdown only, "securing solid positive rnNSE (>0.105+)". No measured number appears in the file. Treat as an unverified claim.

**Method (the most complete code in the batch besides arsen123).**
- Predictors shared by all cells: simplified GHG effective radiative forcing low-passed with two timescales (tau about 4 yr fast, about 60 yr slow, chosen by leave-one-scenario-out fit of global-mean tas), plus 2 principal components of the aerosol emission fields (fast-filtered). Ridge penalties 1.0 on GHG columns and 30.0 on aerosol columns.
- Per cell, variable, month window (+/-30 days) and 29 tail-dense quantile levels (0.005 to 0.995), ridge regression of the quantile on those predictors. Temperatures are deseasonalised first (3-harmonic climatology); pr goes through a cube root with a 0.001 mm/day zero threshold. Quantile crossing fixed by sorting.
- Each historical or training day is converted to a forcing-free knot coordinate (probability integral transform in quantile-knot space; beyond the outer knots the distance is measured in local tail-width units, capped at 30). **Dry days get a depth coordinate by distance to the nearest wet day** (`dry_coords`), so deep dry spells stay dry when wet-day frequency changes. This is aimed at CDD.
- Emulated day = inverse transform through the target year's quantile function. The same template year is used for all variables and all cells, so spatial and cross-variable coherence is kept.
- Template choice: analogue matching on GMT. Weights `exp(-0.5 ((g_pool - g_target) / sigma)^2)` with sigma 0.45 K; if the effective sample size is under 2M, widen to the 2M nearest years. Sampled without replacement.
- 48 members (config) averaged after computing indices per member (unweighted mean). Optional export of member 0 daily fields for the compliance check.
- Run in latitude bands (4 rows each, 48 bands, 2 passes to keep disk under 70 GB), process pool, checkpointed per band.

**Data.** Full-resolution from Hugging Face by default (`RESOLUTION = "full"`); one file downloaded at a time, repacked into per-band memory maps, then raw file deleted. Lite mode exists and the markdown says it scores about -0.45 on the LB.

**Validation.** Leave-one-scenario-out on SSP3-7.0 (HOLDOUT "370"). Full mode scores every 6th latitude band of the first pass with 16 members using an approximate metric (cos-lat weighted, no AR6 region averaging), labelled "subset of bands, approx". Lite mode uses the official rnNSE. Printed values are not stored. A tuning grid (aerosol PCs 0/2/3, template sigma 0/0.5/1.0) exists but RUN_TUNING is False.

**Runtime/hardware.** CPU, internet on. About 5.5 GB RAM per worker; validation about 10 min; the full run is hours (a multi-pass design with an ETA logger). Disk up to 70 GB.

**Rule concerns.** None visible: daily fields, indices from them with the official-equivalent code, unweighted mean over members. The "Gold SOTA" and ">0.105" wording is unsupported. Hyperparameters appear to be set from SSP3-7.0 holdout, not from the leaderboard. Training pool includes SSP years, which is permitted training data.

**Worth borrowing (high value).**
- Tail-aware PIT with local tail-width extrapolation: handles the case where a future extreme exceeds anything in the training year's quantile table.
- Dry-day depth coordinate by distance to the nearest wet day: directly targets CDD, CWD, R10mm and R95p interactions that plain quantile mapping breaks.
- Two forcing timescales plus aerosol PCs in the predictor set.
- GMT-analogue template selection with an effective-sample-size guard.
- Band-wise processing with per-band checkpoints, which makes a long run restartable.

---

## 7. chaitanyajamble / climx-extreme-aware-climate-model-emulation-1

**Title:** "ClimX: Extreme-aware climate model emulation 1". No score.

**Method.** A generic "template" script. It reads `sample_submission.parquet` and tries to find long-format training tables (parquet/csv) containing the 15 index columns. For each index it fits a ridge-regularised polynomial in time (degree 1, 2 or 3 picked by leave-one-scenario-out nNSE on the annual global-grid index values), then writes predictions by nearest-cell mapping into the sample file. The competition's training data are NetCDF daily fields, not index tables, so the discovery step finds nothing and the code falls back to writing the **unchanged sample submission** ("template values will be kept"). The cross-validation metric is a global nNSE approximation without the AR6 regions.

**Data.** Sample submission only in practice. CPU, internet on.

**Validation.** Would be leave-one-scenario-out on index tables; effectively never runs.

**Rule concerns.** Direct per-index time-trend prediction with no daily fields: not compliant. In practice it just resubmits the host baseline.

**Worth borrowing.** Nothing.

---

## 8. arsen123 / climx-native-gmst-analog-emulator

**Title:** "ClimX Native GMST Analog Emulator" (first line of the markdown: "ClimX Daily Analogs | Scenario Holdouts and Rain Mapping"). **Claimed scores (markdown, by the author):** v7 public rnNSE **0.10015**, submission **58810072**, "COMPLETE", "not first place"; its previously measured native-grid three-scenario validation mean **0.14428**. The table in cell 10 (typed in by the author, not an output) gives native full-land rnNSE per held-out scenario:

| Held out | v7 | monthly-rain candidate |
|---|---|---|
| SSP1-2.6 | 0.03597778 | 0.03599771 |
| SSP3-7.0 | 0.18031437 | 0.18032632 |
| SSP5-8.5 | 0.21654227 | 0.21662130 |

The author's computed mean for the monthly-rain candidate is shown as the notebook's printed value in code but not stored; from the three rows above it is about 0.1443. The monthly rain gains are about 0.00002 to 0.0001 per scenario (tiny).

Important detail: the public score for SSP2-4.5 (0.10015) sits between the SSP1-2.6 holdout (0.036) and SSP3-7.0 holdout (0.180), so the holdout mean over-states it. The SSP1-2.6 fold is extrapolation to a cooler, lower-forcing world and is the weak one.

**What runs in the notebook.** Only a small, CPU, lite-grid walkthrough (12x18, 4 members): fit on historical plus SSP1-2.6 plus SSP5-8.5 (SSP3-7.0 held out), generate daily fields, apply the official xclim 0.59.1 index functions, unweighted mean, lite regional rnNSE (value not stored), then refit on all three and write a "debug" parquet by nearest-neighbour replication (deleted before output). It says plainly this is **not** the 0.10015 artifact.

**The native method (from the embedded source zip, scripts `v3/emu.py`, `v3/gm.py`, `final9.py`, `candidate9.json`).**
- Global temperature: ERF-style GMST model. GHG effective radiative forcing from log CO2, sqrt CH4, sqrt N2O and CFC terms, plus a SO2 term, each convolved with an exponential kernel at tau 5 and 200 years, ridge alpha 1e-3, fitted leave-one-scenario-out on annual GMST. Target GMST also adds a decaying shared residual from the training scenarios, `shared_resid * exp(-i / 3)` for the first years (all scenarios branch from the same state).
- Pattern scaling at native resolution: per cell and month, monthly mean (log for pr) and log standard deviation regressed on the forcing-based GMST. Daily series come from periodic linear interpolation between mid-months.
- Daily weather: a pool of native-resolution training years (historical from 1933, plus training SSP years). For each target year, K = 160 realizations ("hybrid" selection): a share `0.6 * exp(-i / 1.5)` of members are the same calendar year of training SSPs (early years), the rest are the nearest years by forced GMST, weighted `exp(-|dG| / 1.5)` with largest-remainder integer counts.
- Each chosen year is shifted by the pattern-scaled forced change between its GMST and the target GMST. Temperature gets mean shift plus a variance rescale (`exp(bs * dG)`, `t_shrink` 0.9, `bs` clipped to [-0.2, 0.2]) and a **finite-pool mean correction at daily-field level** (`center` 0.5) so the analog pool's mean matches the model. SO2 extra predictor weight 0.5.
- Precipitation: seasonal quantile-delta mapping, linear in forcing-GMST with strength 0.8; the candidate uses monthly (+/-30 day) quantiles and periodic interpolation (`quant_month`, `qsmooth`). `pr_center` 0.5 and `pr_extra` 0.3 recentre the quantile table to the pool.
- Indices from a validated GPU implementation of the xclim definitions, **unweighted mean over members only**. Ocean cells (unscored) are produced by the same emulator in a second pass.

**Data.** Native 192x288 daily tas, tasmax, tasmin, pr (compacted to int16 and cached; the README of the run asks for about 450 GB disk). Lite files give only forcings and GMST. Output for the walkthrough uses lite data and nearest-neighbour replication.

**Validation.** Three independent scenario holdouts (SSP1-2.6, SSP3-7.0, SSP5-8.5), each excluded from every fit and analog pool, native full-land rnNSE. The author notes that repeated selection on only three scenarios is a limitation.

**Runtime/hardware.** Native run needs an 80 GB CUDA GPU and about 450 GB disk (markdown). Walkthrough is CPU, internet on (installs xclim 0.59.1 and pulls its own source from the Kaggle API).

**Rule concerns.** The author documents compliance: corrections act on daily fields, only an unweighted realization mean touches indices, no external data. It cites an organiser clarification (discussion 757634) that fixed same-year daily sampling selected by training-scenario validation is allowed. Worth re-reading that thread before we copy the same-year sampling; the selection weights were tuned on the three training-scenario holdouts, not on the leaderboard. License is MIT for code, competition-derived caches are not redistributed.

**Worth borrowing (highest value in the batch).**
1. A forcing-driven GMST with two long timescales (5 and 200 years) and a SO2 term, validated leave-one-scenario-out, plus a decaying shared residual early on.
2. Hybrid analog selection: same-calendar-year training-SSP days early, nearest-GMST years later, with soft weights and integer counts.
3. Daily-field finite-pool correction (matching the pool's mean and log-std to the model) so a limited year pool does not bias the forced response.
4. Monthly quantile-delta mapping for pr (tiny gain, but all folds improved).
5. Three-fold scenario holdout reporting per fold, so a fold like SSP1-2.6 that fails to extrapolate is visible. The gap between holdout mean 0.144 and public 0.100 shows the SSP2-4.5 target is harder than the SSP3-7.0 and SSP5-8.5 folds.
6. A tested GPU index implementation regression-checked against `indices_xclim.py`.

---

## 9. chaitanyajamble / climx-extreme-aware-climate-model-emulation-2

**Title:** "ClimX: Extreme-aware climate model emulation 2". No score.

**Method.** A refactor of the honghanh baseline: same constants (54 members, ridge alpha 10, ref years 1961 to 2014, base period 1961 to 1990, lite global model plus pattern scaling, delta mapping), wrapped in a `Config` with a time budget (default 420 min; the ensemble is shrunk automatically, minimum 6 members, if the timed estimate is too slow).
- Tier FULL: same as the baseline using the full-res historical cache, indices from daily fields, unweighted mean.
- Tier LITE (used when no full-res data are available): lite ensemble indices, then `prediction = sample climatology + bilinear(lite forced change in index space relative to the detected reference period)`. This works on index maps and anchors on the host sample submission.
- `finalize_submission` clips each index to a valid range (index-space clip) and substitutes sample values for non-finite results.

**Data.** Lite (downloadable from Hugging Face) plus optional full-res hist file; CPU, internet on.

**Validation.** Lite SSP3-7.0 holdout with at most 12 members, global cos-lat nNSE (no AR6 region averaging), compared to a constant-truth-mean baseline. No stored values.

**Rule concerns.** FULL tier is the baseline pipeline and is compliant. LITE tier is an index-map transform anchored to the host baseline: not compliant and, by the baseline author's own numbers, near -0.46 on the LB anyway.

**Worth borrowing.** The automatic member-count reduction from a timed single member-year (handy for fitting a run in a fixed session limit). Otherwise it adds nothing over notebook 1.

---

## What to borrow (ranked)

1. **GMST-analog daily weather with strong forcing physics (arsen123).** The only notebook here with a verified public score above the 0.034 host level (0.10015 by the author's own statement). Core ideas: ERF-based GMST with 5 and 200 year timescales plus SO2, native-grid per-cell and per-month mean and log-std pattern scaling, 160 members, hybrid analog selection (same-year SSP days early, nearest GMST later), daily-field finite-pool mean correction. This is our reference architecture. Gap to the top (0.12458) is about 0.024, so the remaining gains are in the quantile and variance handling, not the global model.
2. **Quantile morphing with tail-aware PIT and dry-day depth (rishabh).** Likely the route to the 0.105 to 0.111 cluster, since the same family at one timescale (ClimateWeaver, 128 members) only reached 0.03697 public. Borrow the dry-spell coordinate for CDD/CWD, tail-width extrapolation, two-timescale plus aerosol-PC predictors, and the analogue GMT sigma with effective-sample-size guard. Its ">0.105" claim is unverified in the file, so test it ourselves with a scenario holdout before relying on it.
3. **Exponential tilting and stratified resampling of analog years (from `anything`).** Use on daily-field year selection only: tilt weights so the weighted GMST equals the target GMST, then draw members by stratified resampling. Cheap variance reduction at a fixed member count.
4. **Validation protocol.** Hold out each of SSP1-2.6, SSP3-7.0 and SSP5-8.5 in turn at native resolution and report all three (arsen123: 0.036, 0.180, 0.217 for v7). SSP2-4.5 sits in the middle, so average the folds carefully and watch the SSP1-2.6 extrapolation fold. Use the official AR6 mask (honghanh embeds it) and never compare lite scores to native scores.
5. **Native-grid cache and band processing (honghanh, rishabh).** int16 0.01 K temperatures, float16 mm/day, per-latitude-band memory maps, per-band checkpoints, raw files deleted after repack. Makes native runs restartable on limited disk.
6. **GPU or vectorised index code regression-tested against `indices_xclim.py` (arsen123, rishabh).** Needed because 100 or more members at 192x288 over 86 years is the cost driver.
7. **Monthly (+/-30 day) quantile-delta mapping for precipitation (arsen123).** Gains of about 0.00002 to 0.0001 rnNSE per fold, so low priority, but consistent across folds.
8. **Time-budget member shrinking (chaitanyajamble-2).** Minor convenience.

## What to avoid

- Any index-space operation: blending submissions (rank-1, anything), per-index generator choice, per-index thresholds on a score (anything), clipping or smoothing index maps, sample-baseline anchoring (chaitanyajamble-2 lite tier), hand-made warming offsets (avikdas567), polynomial index trends (chaitanyajamble-1). All of these are forbidden by the rules as quoted in the rank-1 notebook's own markdown.
- Treating any "SOTA", "Rank 1" or ">0.105" label in these notebooks as evidence: none has a stored score output, and two (rank-1, PINN-Clim) do not run a real emulator at all.
- Lite-grid emulation followed by nearest or bilinear upsampling (about -0.46 on the LB per honghanh's markdown).

## Open points to check

- Read organiser thread 757634 on fixed same-year daily sampling before adopting arsen123's same-year member share.
- The maverickss26 notebook `climx-sota-main-track` is the source of both the giswlh and (probably) the rishabh approach. It is not in this batch and is worth reading in another batch.
- The 0.10015 and 0.03697 public scores come from the authors' own text; I could not verify them from stored outputs.
