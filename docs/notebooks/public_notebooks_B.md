# Public ClimX notebooks, batch B (9 notebooks)

Read as text only (JSON parsing of the .ipynb cells, plain reading of the .py files, and static listing and reading of base64 zip payloads embedded in two notebooks). Nothing was executed, imported or run. Nothing under refs/ was modified. Scores below are quoted from the notebook title, markdown, stored cell outputs, or from files inside embedded archives, and each says where it came from. None of the 7 ipynb files in this batch has any stored cell output, so no printed run log exists for them; the only "outputs" are numbers typed into markdown or embedded JSON.

Context used for comparison (from the task brief): leaderboard on 2026-12-08, top 0.12458, cluster of about 20 teams at 0.107 to 0.111, host baselines about 0.034.

Common pattern across the batch: almost every method is "pick real historical daily weather from NorESM2-MM (a template year), add a fitted forced change that depends on global mean temperature (GMST), compute indices on each member, average indices over members". Validation on a held-out training scenario (SSP3-7.0) is consistently far more optimistic than the leaderboard.

---

## 1. attentionjp / notebooka715de674a

File: notebooka715de674a.ipynb (1 code cell, about 1,340 lines, comments in Japanese). Title is only the auto-generated slug. Internet on, no GPU.

- Claimed score: none shown anywhere. The only number in the code is a unit-test string "old=+0.06104" for a SSP3-7.0, n=4 members, config `aer2d_05` check, printed by the code at run time (not stored). No leaderboard score, no stored output.
- Method: this is "Step 1" of a multi-step project, labelled a safe baseline. It builds assets and a land-only (AR6 mask) validation harness; it does not write a submission file.
  - Global model: ridge (alpha 10) from forcing features (log CO2, sqrt CH4 and N2O, CFC11eq, CF2Cl2, five global-mean aerosols, plus exponential moving averages with tau 5 and 30 years) to annual GMST.
  - Daily fields: a real historical year (REF_YEARS 1932 to 2014, 83 reference years) is the template; member k uses reference year `ref_year_for(i, k, stride 7)`. Daily tas, tasmax, tasmin get an additive monthly delta, pr gets a multiplicative delta (clipped to a factor of 0.2 to 5), all linearly interpolated from monthly to daily.
  - Delta source: a mix of the lite (12x18, bilinearly upsampled) pattern scaling and a full-resolution 2D pattern scaling (`FullPatternScaling2D`) fitted on monthly full-res means; a weight `ps_w_pr` (0.5) blends them for precipitation, `ps_w_temp` 1.0 means full-res only for temperature. There is also an aerosol term: the leading SVD component of the standardised aerosol feature residual (after removing the GMST trend), scored per year and multiplied by a per-cell coefficient (`aer_w` 0.6, ridge penalty 60).
  - Variance: temperature residuals around the monthly curve are scaled by `exp(fitted log-std response * dG)` (the `VarScaling` class).
  - Precipitation: a "sharpen" step (`pr_sharpen` 0.03 times dG) that raises wet-day intensities to a power while keeping the monthly total.
  - Physical ordering: tasmax clamped to be at least tas, tasmin at most tas.
- Data: lite files for forcings and the GMST/pattern fits; full-resolution historical and the three training SSP files downloaded from Hugging Face (`isp-uv-es/ClimX`, `full/`), optionally with an HF token, compacted into int16 (temperature, 0.01 K) and float16 (pr) caches. A land-only cache (about land cells of 55,296) and a "dilated" land mask (4-cell dilation) are used for speed. Truth indices for the three training scenarios are computed from full-res daily data with its own Numba engine, unit-tested against a NumPy version.
- Validation scheme: 3-fold leave-one-SSP-out (hold out each of SSP1-2.6, SSP3-7.0, SSP5-8.5 in turn, train on the other two plus history), N_VAL_FAST = 16 members, 192x288 land cells, AR6-region nNSE (`region_nnse_land`). Three configs compared: `ref_83y`, `full_pr_05`, `aer2d_05`. The table is printed at run time as "STEP 1 BASELINE: 3-FOLD LEAVE-ONE-SSP-OUT CV"; no values are stored.
- Runtime and hardware: Numba with 4 threads, CPU. Code text claims about 828x speed-up of the Numba land engine over an older path (`~828/(dt_4)` in a log string; it is a formula, not a measured value). Needs large disk in /tmp for the 32 GB class raw downloads.
- Rule concerns:
  - Indices are computed by a self-written Numba/NumPy engine, not the official xclim code. Its CWD uses `pr >= 1` (see notebook 7 for why that differs from the official definition at exactly 1 mm/day). The rules (as paraphrased in notebook 7's RULES_VERIFIED.json) require the official index code.
  - Land-only validation mask is built from an embedded base64 AR6 mask, not the organiser file; fine for validation, not a leak.
  - The AR6 mask blob is identical to the one in masakane's notebook.
  - No direct index prediction, no per-index mixing, no index-map transform in the code read. Averaging over members is the permitted route.
  - Fitting choices (the three configs) are picked on training-scenario cross-validation, not on the leaderboard.
- Borrow:
  1. The 3-fold leave-one-SSP-out harness on the full-res land grid, with a fast Numba engine, as our cross-validation loop (lets us compare ideas in minutes per member instead of hours).
  2. The aerosol term: a single residual principal component of the standardised aerosol field that explains regional drift not carried by GMST. It is the only idea here that targets the SSP2-4.5 specific aerosol pathway (SSP2-4.5 is between SSP1-2.6 and SSP3-7.0 in forcing, so an aerosol path that is not a function of GMST is a plausible source of regional error).
  3. Fusing a full-res pattern-scaling delta with a lite one for precipitation only (a regularisation of noisy precipitation slopes).
  4. int16/float16 caches plus a land-only cache to cut RAM and disk.

---

## 2. franciscoangulo / climx-d01-daily-quantile-research-audit

File: climx-d01-daily-quantile-research-audit.ipynb (5 cells, 467 KB, almost all of it two base64 zip archives). No stored cell outputs. Internet off. CPU notebook that only re-materialises source and aggregate files and replays statistics. It is not a competition submission.

- Claimed score: this notebook claims no new score. Its markdown table quotes two earlier official entries by the same author, both built from maverickss26's public engine (notebook 4):
  - entry 57777154, public score 0.03070 (64-member run);
  - entry 57777260, public score 0.02852 (32-member control).
  Source: markdown table and `OFFICIAL_HISTORY.json` inside the embedded archive (observed 2026-11-10). The same JSON gives a held-out SSP3-7.0 validation of 0.1817 at 64 members against 0.1681 at 16 members for that engine. The gap between those validation values and the leaderboard values (0.1817 against 0.03070) is the main lesson.
- Method tested (study D01): add three quadratic greenhouse-gas features to the conditional daily tasmax quantile model of maverickss26 (27 quantiles per cell and month, ridge penalty 100 "training-year equivalents" for the new features, intercept 0, GHG 1, aerosols 30 for the old ones), versus the linear control. Features are residualised and standardised on training data only. Everything is daily tasmax at full resolution, 8 fixed latitude bands (indices 3, 9, 15, 21, 27, 33, 39, 45; 4 rows x 288 longitudes each), SSP3-7.0 held out, history plus SSP1-2.6 and SSP5-8.5 for training.
- Result (markdown and RESULT.json): truncated CRPS of the linear control 1.147990597042 K; quadratic-GHG 1.147817949760 K; reduction 0.000172647282 K (0.015039 %, needed at least 0.25 %); paired 95 % 10-year block-bootstrap interval for the reduction [-0.000426511220, 0.000845747464] K. Both gate conditions fail, so the control is retained. A negative screening result.
- Data: full-res Hugging Face data in a private 200 GB store (author's machine); not read by the notebook.
- Validation: held-out SSP3-7.0 only, preregistered protocol (PROTOCOL.md), explicitly not the official AR6 land-region 15-index metric.
- Runtime and hardware: the original screen ran on one GPU: 205.5621 runner seconds, peak 0.26576 GiB CUDA memory, peak RSS 4.57804 GiB (markdown). A GPU sufficient-statistics fit of the quantile ridge (`daily_model.py`) replaced the NumPy loop.
- Rule concerns: none for this notebook (daily fields only, no index tricks). The author states that earlier "neural index-residual families" predicted indices directly and are therefore excluded. The embedded RULES_VERIFIED.json (read 2026-11-10 from the competition page) summarises: no external CMIP6 data or CMIP6-pretrained models; daily fields first then official indices; only unweighted realisation means; forbidden: fitted index-map transforms, bias corrections, smoothing, weighted blends of indices across models; public code under an OSI licence and shared in a competition notebook or forum; maximum 10 team members; prizes EUR 1,800 / 1,000 / 500; finalist checks required.
- Borrow:
  1. The negative result itself: more flexible forcing features (squared and cross terms of fast and slow GHG response) give no measurable benefit on SSP3-7.0 daily tasmax. Do not spend time there.
  2. Truncated-CRPS on daily quantiles (pinball loss over probabilities 0.01 to 0.99) with a paired block bootstrap as a cheap daily-field screen that is independent of index definitions.
  3. The rules summary (see above) as a checklist for the final write-up.
  4. Preregistration of one hypothesis, one gate, to avoid the leaderboard-fitting rule.

---

## 3. masakane / climx-baseline-lb-0-03368

File: climx-baseline-lb-0-03368.ipynb (18 cells, no stored outputs). T4 GPU flagged in metadata but the code is NumPy/multiprocessing, so GPU is not used. Internet on. Title: "ClimX Baseline | LB 0.03368".

- Claimed score: 0.03368 leaderboard, from the title only (no stored output). The markdown also states, for the earlier lite pipeline: "scores about -0.46 on the leaderboard even though it reaches about +0.19 locally", and that on the lite SSP3-7.0 holdout "even the true indices score -0.29 after a 2x coarsen + nearest upsample, and -0.47 after 3x". That is the clearest public evidence that lite-grid methods lose to per-cell offsets.
- Method (three stages):
  1. Global model (lite data): ridge (alpha 10, "chosen on the SSP3-7.0 holdout") from forcing features to annual GMST (same features as notebook 1).
  2. Pattern scaling (lite): per cell, month, variable `mean = a + b * GMST`; the forced change between target and reference year is computed on the 12x18 grid and bilinearly interpolated (periodic in longitude) to 192x288.
  3. Delta mapping (full res): daily weather is one real historical year (1961 to 2014) from the full-res NorESM2-MM output plus the interpolated forced change. Temperatures additive, tas/tasmax/tasmin ordered; pr, huss, sfcWind multiplicative (log delta clipped 0.2 to 5). Percentile thresholds for WSDI, CSDI, R95p from full-res 1961 to 1990.
  - Members: N_MEMBERS 54 (every reference year used once per target year, rotated by `ref_year_for` with stride 7); N_MEMBERS 1 is deterministic. A markdown warning asks users to confirm member averaging with the organisers; later notebooks cite forum thread 750174 as confirming unweighted realisation means.
  - Only tas, tasmax, tasmin, pr at full resolution; huss, psl, sfcWind kept at lite resolution since no index uses them.
- Data: lite for fits; full-res `hist_train_1932_2014.nc` (31.9 GB) pulled from Hugging Face once and packed into int16/float16 cache (about 8.7 GB), raw file deleted. Optional full-res SSP3-7.0 truth (33 GB, cached as about 290 MB npz) for exact validation (`RUN_FULL_VALIDATION`, default off).
- Validation: SSP3-7.0 holdout. Default quick lite check (about 20 s) using an approximate AR6 land mask; optional exact 192x288 check with the embedded official mask. No numbers stored.
- Runtime and hardware: not stated in a measurement. Four worker processes; 54 members at full res; disk needs about 34 GB scratch.
- Rule concerns: indices come from a NumPy re-implementation described as "checked against the official xclim code", with `CWD = longest_run(pr >= 1)` (the audit in notebook 7 found the official code uses `> 1`). Otherwise fine. This notebook is the origin of the "weather template plus delta" family and of the stride-7 member rotation reused in notebooks 1 and 8.
- Borrow:
  1. Full-resolution base weather, not lite upsampling. This one change moves the leaderboard from -0.46 (lite) to 0.03368 (full) per the title and markdown.
  2. Embedded official 192x288 AR6 mask (base64) and region nNSE reproduction, so validation matches the metric.
  3. Compact int16 (0.01 K) and float16 caches (about 8.7 GB for four variables over 54 years).
  4. Honest local-versus-leaderboard calibration: local lite +0.19 against leaderboard -0.46.

---

## 4. maverickss26 / climx-sota-main-track

File: climx-sota-main-track.ipynb (27 cells; writes a `climx_sota` package of six modules with `%%writefile`). No stored outputs. Internet on, no GPU. Title "climx_sota_main_track".

- Claimed score: none on the notebook itself. The markdown says: "lite LOSO validation gave +0.23, but the lite submission scored -0.45 on the leaderboard", and defaults to full resolution. Independent reproductions in notebook 2 give leaderboard 0.02852 (32 members) and 0.03070 (64 members); notebook 7 mentions a related retained file at 0.07618 (see there). The notebook's own full-resolution leaderboard score is not stated.
- Method (the most developed of the template families):
  1. Forcing to predictors: GHG concentrations turned into a Myhre-style effective radiative forcing (5.35 ln CO2 ratio, 0.036 sqrt CH4, 0.12 sqrt N2O, 0.26 CFC11eq, 0.32 CF2Cl2 as written in `forcing.py`), then low-pass filtered with a fast and a slow response (two-box ocean; timescales chosen by leave-one-scenario-out fit of global-mean tas); two leading principal components of the standardised log-scaled aerosol emission fields, low-passed with the fast timescale. Predictors are shared by all cells.
  2. Distributional pattern scaling: per cell, per variable, per month, 25 daily quantiles (tail-dense `PROBS`) of a training year are regressed on the predictors by ridge (RIDGE_GHG 1.0, RIDGE_AER 30). Mean, spread, tail and wet-day frequency all respond to forcing. (Notebook 2 describes the final engine as 27 quantiles; the author may have changed it.)
  3. Weather resampling: a real training year is the template. Each template day is converted to a forcing-free quantile coordinate (probability integral transform), then mapped through the target year's quantile function. Beyond the 1st and 99th percentile the extremes are rescaled by local tail width; dry days are ranked by dry-spell depth. Templates are drawn from years whose emulated global temperature is within `TEMPLATE_SIGMA` 0.5 K of the target year's. The same template day is used for all cells and variables, so spatial coherence, persistence and cross-variable consistency are kept.
  4. Indices from the daily tas/tasmax/tasmin/pr of M = 32 members (MEMBERS_DEFAULT 32), averaged. The module `indices.py` is claimed to reproduce `src/indices_xclim.py` "exactly (tested to float32 precision)". Notebook 7 shows an edge case where this is false (CWD at exactly 1 mm/day).
- Data: full-resolution Hugging Face files downloaded one at a time (the markdown says "2 x 165 GB"; the stated disk peak is about 67 GB with `N_PASSES` 2), repacked to int16, processed in two latitude halves in 48 four-row bands, with checkpointing; Kaggle writes about 90 to 100 GB maximum. Lite mode also available.
- Validation: leave-one-scenario-out, SSP3-7.0 (`HOLDOUT "370"`) on every 6th latitude band of the first chunk (four bands), 16 members, about 10 minutes. `RUN_TUNING` (small hyper-parameter sweep) is lite-only and off by default. The official ClimX repo is cloned at run time for the exact metric and submission writer.
- Runtime and hardware: markdown: download about 1 h, repack about 25 min, validation about 10 min, prediction about 1.5 to 2 h on 4 CPUs, 12 h Kaggle limit, about 5.5 GB RAM per worker (6.5 GB budget).
- Rule concerns: the code produces daily fields first and indices after; member averaging only. Index code is a re-implementation rather than the official one (see CWD discrepancy). The author flags that members averaging should be confirmed (later confirmed per notebook 6). No leaderboard-tuned parameters visible. Licence of this code is Apache-2.0 per notebook 2 and 7.
- Borrow:
  1. The quantile (distributional) formulation: indices are driven by tails, wet-day frequency and spells, so mapping template days through a forced quantile function is better matched to the metric than mean-delta plus fixed variability.
  2. Shared template day across cells and variables to keep realistic spatial and cross-variable coherence.
  3. Template selection by closeness of GMST, which removes the mismatch between a cold 1961 template and a warm 2090 target.
  4. Band-wise streaming at full resolution with checkpoints (48 bands).
  5. Mixed fast/slow ERF predictors, with the caveat from notebook 2 that quadratic extensions did not help.
  6. Caution: this exact engine, reproduced privately, scored 0.02852 and 0.03070 on the leaderboard, not near the top cluster.

---

## 5. farhanagilalmunzid / notebookfcca98bc61

File: notebookfcca98bc61.py (script, 20 KB; Kaggle "notebook" exported as a percent-format script, so the markdown is in `# %% [markdown]` comments). No outputs. Internet on, no GPU.

- Claimed score: none shown. The text says "Expected score: a climatology emulator is the mean predictor ... expect a public score near 0".
- Method: the organisers' `ClimatologyBaseline` re-implemented: monthly means of tas, tasmax, tasmin, pr from the lite historical files (reference 1985 to 2014 if present, else all), cubic interpolation of the 12 monthly values to daily for 2015 to 2100, no forcings at all. Predicts only the four variables used by the indices. Indices computed from these smooth daily fields (own NumPy code with documented simplifications, e.g. GSL southern-hemisphere handling), percentile thresholds from training data per cell. Lite 12x18 indices upscaled to 192x288 by nearest neighbour (`interp(method="nearest", fill_value="extrapolate")`), then written to `submission.parquet` with a format check.
- Data: lite only (12x18 plus nearest upsample).
- Validation: none; there is only a format check (columns `row_id` plus the 15 indices, 86 x 192 x 288 = 4,755,456 rows, no NaN).
- Runtime and hardware: CPU, light.
- Rule concerns: none (daily fields first). The per-cell loop for GSL is slow but legal.
- Borrow: only the submission-format checks and the full-grid coordinates (`LAT = -90 + i * 180/191`, `LON = i * 1.25`) with the row order (time, lat, lon). Notebook 3 uses `np.linspace(-90, 90, 192)`, which is the same grid. Otherwise nothing; it is a pipeline smoke test.

---

## 6. arsen123 / climx-native-daily-delta-scenario-validation

File: climx-native-daily-delta-scenario-validation.ipynb (22 cells; writes seven source files with `%%writefile`). One stored data structure: a `VALIDATION` dict of measured results (typed into a code cell), and one markdown paragraph interpreting it. Internet on. Default run is a lightweight audit with `RUN_LITE_VALIDATION = False`. Code version hash `316fea07...`, original code MIT.

- Claimed score: no leaderboard score. Measured validation only, all on SSP3-7.0 held out, quoted exactly from the stored `VALIDATION` dict and markdown:
  - Lite 12x18 proxy, 8 members: mean model 0.12624004960064045; with variance model 0.1349010349331298 (GMST RMSE 0.22336285995766092 K).
  - Native sample (368 cells, 8 per AR6 region, all 86 years): mean model 0.03790398851003349; with variance 0.04625379508130776 (8 members); 24 members 0.07039467322214166.
  - "native_fitted8" (native-resolution fitted coefficients, 8 members) 0.11081435489949423.
  - "native_selected24" 0.13263292808541852; "native_rain24" 0.13993798997231285; "native_rain53" (53 members) 0.14454604244216657.
  - Second spatial draw (736 cells, 16 per region, seed 20261120, after selection) "native_confirm53": 0.14695633662439782 (markdown: 0.146956).
  - Per-index for native_confirm53: TXx 0.2740, TNn 0.1665, SU 0.2945, TR 0.3472, FD 0.1266, ID 0.1578, WSDI 0.4144, CSDI 0.0022, GSL 0.6025, Rx5day -0.0286, CDD -0.0198, CWD -0.0207, R95p -0.0375, R10mm -0.0271, SDII -0.0475. Temperature indices carry the score; precipitation indices are all negative.
  The markdown states these are "not leaderboard estimates", hyper-parameters were compared on the SSP3-7.0 split so it is not an untouched test, and "full-grid public evaluation can differ". Given the gap seen elsewhere (notebook 2: validation 0.1817 against leaderboard 0.03070), treat 0.147 as an optimistic ceiling, not a forecast.
- Method:
  1. Ridge (alpha 10) from forcing features (log CO2, sqrt CH4 and N2O, halocarbons, global-mean aerosols, plus EMA with tau 5 and 30) to global temperature.
  2. Monthly local daily-mean pattern scaling `mean = a + b * (GMST - ref)`, with temperature additive and pr/huss/sfcWind multiplicative (log delta clipped to +/-2).
  3. Native historical daily weather (53 reference years 1961 to 2013, one per member) provides internal variability; optional temperature residual amplitude change from a fitted daily standard-deviation response (clipped, scale factor clipped to exp(+/-0.4)); `rain_shape` option morphs the precipitation distribution (power transform with exponent from the fitted log-CV response, clipped, then monthly mean preserved), zeros stay zeros.
  4. Spatial smoothing (Gaussian, 1 cell) applied only to fitted model parameters (coefficients), not to index maps; the author cites forum discussions 759538 (parameter smoothing), 750174 (unweighted realisations), 752230 (training weather at inference) as rule clarifications.
  5. tasmax and tasmin ordered around tas. Indices from the organiser's pinned MIT code (`src/indices_xclim.py`, commit 142de09...), per-member, unweighted ensemble mean (53 members).
- Data: Hugging Face full files (historical 1932 to 2014, SSP1-2.6, SSP3-7.0, SSP5-8.5); no SSP2-4.5 targets read. Native cache: lossless float32 in cell-by-day layout. Needs about 250 GB disk and about 64 GB RAM, 4 CPU cores; not feasible inside a Kaggle notebook, so the notebook is a documentation and audit release, with commands for a local run.
- Validation scheme: SSP3-7.0 excluded from fitting and from the analog pool; 368 stratified cells (8 per AR6 region, region-weighted by cos latitude) and a second draw of 736 cells; hyper-parameters (variance, rain-shape, member count) compared on this split. An official-index batching regression test matches 14 indices exactly and SDII within 2.86e-6.
- Rule concerns: none seen. It uses the official index code, daily fields first, unweighted realisation mean, parameter (not map) smoothing. It declares no index bias correction or clipping. One caveat: smoothing of fitted parameters is declared permitted by the author citing forum 759538; we should re-read that thread ourselves before copying.
- Borrow (highest value in this batch):
  1. The decisive step: fitting pattern-scaling coefficients at native resolution (from full-res monthly means and stds) instead of upsampling lite coefficients. On the 368-cell sample, `native_mean` 0.0379 versus `native_fitted8` 0.1108 for 8 members (about +0.073).
  2. More members (8 to 24 to 53): 0.0463 to 0.0704 (no-fit) and 0.1108 to 0.1326 to 0.1445 (fitted), so ensemble size still adds about +0.01 to +0.02 at 24 to 53 members.
  3. Rain-shape morphing: 0.1326 to 0.1399 (24 members), and every precipitation index improves (for example R95p -0.0713 to -0.0378).
  4. Variance response for temperature: +0.0083 on the native sample at 8 members (0.0379 to 0.0463), +0.0086 on the lite proxy.
  5. December-30 endpoint: the organiser's 2100 data end on Dec 30; early ablations padded the last day and the author found this matters.
  6. Official-code batching trick: treat members as independent spatial columns so xclim runs once per batch of members (regression-tested against the sequential official code).
  7. The Kaggle-side stratified-spatial validation (8 cells per AR6 region) as a cheap proxy for the full-grid metric.
  8. Pinned requirements (numpy 1.26.4, xarray 2024.7.0, xclim 0.59.1, numba 0.61.2, others).

---

## 7. franciscoangulo / climx-reproducibility-audit-20261115

File: climx-reproducibility-audit-20261115.ipynb (2 cells: a markdown cell and a code cell holding one base64 zip, 415 KB). No stored outputs. GPU, TPU and internet off. The code cell verifies a SHA-256 and extracts source text to disk, then prints `results/summary.json`. It never reads competition input.

- Claimed score: no new score. The summary JSON inside the archive states a retained public score 0.07618 (submission ref 58330114, receipt 2026-11-14T03:34:33.887Z), which the audit says is historical and not produced by this audit. Overall status "BLOQUEADO" (blocked). It describes the retained file as a 32-member exact equal-weight mean (file name hint "aer0x32"); the archive contains the maverickss26 engine plus an "ERF" variant of `forcing.py`. I did not decode the parquet or compare it; this inference is from names and the audit text.
- What it audited (all synthetic, CPU, no real climate data):
  - T1: 15 indices, two synthetic daily families, noleap calendar, 4 reference years, 3 evaluation years, 4 cells each; 30 index pairs (360 annual values) plus 6 percentile comparisons, against the official wrappers (xclim 0.59.1). Result: original engine 29 of 30 pairs within tolerance, one failure in CWD; repaired copy 30 of 30; percentile comparisons 6 of 6.
  - The defect: for rain of exactly 1 mm/day the engine counts a wet day for CWD (`pr >= 1`) and the official code does not. For 365 days at 1 mm/day the original CWD is 365 and the official is 0; at 0.9999999403953552 mm/day all give 0; at 1.0000001192092896 all give 365. The patch changes only CWD to `pr_mm > 1.0`; SDII keeps `>= 1`. The historical leaderboard effect of this defect is not measured (stated in the JSON: `historical_LB_effect_of_repair_measured` false).
  - T2: predictor and template isolation. Four synthetic cases (aerosol principal components 0 and 2, seeds 0 and 1); the held-out scenario's GMST is never read (altering it by 1.000 K changes no predictor or template assignment); maximum difference 0.
  - T3: the saved 32-member parquet mean compared with a second copy: 4,755,456 rows, 16 columns, 71,331,840 numeric values compared, maximum absolute difference 0.0.
  - A cache-key fix: annual-index cache keys now include source bytes and Python, NumPy, SciPy versions, so an engine edit cannot silently reuse stale caches.
- Rule concerns: the audit says the engine's NumPy index re-implementation does not replace the "official-code route" required by the repository rules (`official_code_route_integrated_in_retained_model` false), and that the repo's finalist reproducibility check, open code and open weights are required. This is the sharpest warning in the batch for any NumPy-index method: the notebook claims "exact agreement" but a boundary case differs. Also lists as open questions "resampling/release questions" for member averaging.
- Hardware and runtime: CPU only; one planned real-year probe was cancelled before execution by the author's own project guard.
- Borrow:
  1. Use the official index code in the final submission path (or at least regression-test against it on real daily fields, not just synthetic ones, and include exact-boundary values such as pr exactly 1 mm/day and temperatures exactly at thresholds).
  2. CWD uses a strict `> 1 mm/day` (official) while SDII and R95p use their own masks. Any NumPy engine copied from notebooks 1, 3, 4, 8 has this bug; the same `>= 1` pattern is in notebook 9's C++.
  3. The cache-key hashing pattern (hash source plus library versions).
  4. Held-out leak test by perturbing the held-out scenario's GMST by 1 K and checking nothing changes.
  5. Reminder: files in this notebook's zip include a film and large audit text; none is useful for modelling.

---

## 8. rishabhbafnaiiitd / sota-climx-high-res-extreme-climate-emulator

File: sota-climx-high-res-extreme-climate-emulator.ipynb (29 cells, no stored outputs). Internet on, no GPU. Title "[SOTA] ClimX: High-Res Extreme Climate Emulator".

- Claimed score: no number. The conclusion says it "achieves strong positive rnNSE on the Kaggle leaderboard" without a value. It also says 86 years of 15 indices across 54 members run "in under 20 minutes on standard Kaggle CPU hardware"; no timing is stored. The title's "SOTA" is not supported by any figure.
- Method: structurally the same as masakane's notebook 3: ridge global model (tau 5 and 30 memory), lite pattern scaling bilinearly upsampled, full-res reference year delta mapping, 54 members (member k uses reference year 1961 + k), tasmax and tasmin ordered around tas, same int16/float16 `CODEC`, same `stride=7` rotation, same embedded AR6 base64 mask, same NumPy indices (`CWD = _runs_max(pr >= 1)`). Presentation is rewritten with long markdown and figures (including statements such as "58 AR6 land regions" and "about 2.1 K total warming by 2100" for SSP2-4.5, which are interpretations, not stored outputs). Notebook 6 says of this author's other notebook (extreme-aware-climate-model-emulation-kickstart, same architecture) that "its score claims are not evidence for this implementation".
- Data: lite plus full-res Hugging Face historical file (31.9 GB) packed to cache.
- Validation: described on the SSP3-7.0 holdout (code and AR6 mask embedded), no values stored.
- Rule concerns: same as notebook 3 (NumPy indices rather than official code, CWD edge). The region count claim of 58 differs from notebook 6, which uses 46 AR6 land regions; I did not verify either from the mask itself.
- Borrow: nothing new beyond notebook 3. Use only as a cross-check that independently written notebooks converge on the same recipe. Do not trust its score claims.

---

## 9. vikramtiwari / climx-native-192x288-truth-extractor (flag: read carefully)

File: climx-native-192x288-truth-extractor.py (script, 35 KB, about 830 lines: embedded C++ source compiled at run time with OpenMP, plus Python driver). No outputs. Metadata: internet on, no GPU, dataset source `dtdoww/climx-full-resolution-data` (a third-party Kaggle dataset), competition source `climx-main-track`.

What it extracts, exactly, and from where:
- Input: the full-resolution NorESM2-MM NetCDF files, found under `/kaggle/input/climx-full-resolution-data` (or any `*hist_train_1850_1931.nc` under /kaggle/input or the working folder), or fetched file by file from `https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/<file>` if the copy from the mounted dataset is slower than 45 MB/s. Files are identified by name: "hist" (hist_train_1850_1931 and hist_train_1932_2014), "train" (train_ssp126, train_ssp370, train_ssp585), "test" (the SSP2-4.5 forcing file), others are "extra".
- Computed from the training files only: for the historical run (1850 to 2014) and the three training scenarios SSP1-2.6, SSP3-7.0, SSP5-8.5 (2015 to 2100), the annual 15 ETCCDI indices (TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL, Rx5day, CDD, CWD, R95p, SDII, R10mm) on every 192x288 cell, by its own C++ code (not the official xclim code). It also computes the 1961 to 1990 per-day-of-year thresholds (tx90, tn10, pr95; 5-day window, type-8 style percentile `h = p(n + 1/3) - 2/3`) and the area-weighted global mean temperature per year.
- From the SSP2-4.5 test file it reads only the forcings (GHG concentrations and the five aerosol fields), using `extract_forcings_h5` on files whose name contains "test". No SSP2-4.5 target variable (tas, pr and so on) is read, and nothing in the code opens a leaderboard file, a solution file or the sample submission. I read the whole `main()` and found no access to SSP2-4.5 daily fields or indices.
- Outputs (written to `--out-dir`): `native_annual_indices_truth.npz` (indices for historical, SSP1-2.6, SSP3-7.0, SSP5-8.5, reshaped to year x 192 x 288, float32), `native_forcings_and_gmt.npz` (forcings for historical, the three scenarios and SSP2-4.5, plus GMT), `native_thresholds_1961_1990.npz`.
- Hardware: stages each 30 GB class file in /tmp (<34 GB), RAM under 8.5 GB, g++ with OpenMP compiled at run time (`subprocess.run` of g++).

Does using it breach the rules? Verdict: no leak of SSP2-4.5 ground truth in the code as read; the "truth" is training-scenario truth, which the rules allow us to use for fitting and validation. Points to flag:
1. The script is clean on SSP2-4.5 (forcings only), but the name "truth extractor" and the third-party dataset `dtdoww/climx-full-resolution-data` are unverified. The dataset's contents, and whether it contains anything beyond organiser files (for example SSP2-4.5 targets), cannot be established from this script. We must not mount or use that dataset; take the full-resolution files from the official Hugging Face repo `isp-uv-es/ClimX` (organiser data) only. Never use anything that could contain SSP2-4.5 truth.
2. The indices are computed with unverified custom C++, not the official code. It has `CWD` on `p >= 1` (the same defect found in notebook 7) and other details that I did not check against the official code (GSL uses `tas >= 278.15`, midpoint at day 181, and an end search conditional on `t - 5 >= mid`; the percentile uses all days in a 5-day window across years; R95p thresholds could be computed over all days rather than wet days, since `pr95` is built by `climx_percentile_doy` on whichever array is passed). So even for training scenarios its outputs should be regression-tested against the official `src/indices_xclim.py` before any use as validation truth.
3. The code compiles and runs a native library at run time (g++, ctypes); that is acceptable for our own review but we would copy ideas, not run it blindly.
- Borrow:
  1. The file-major staging strategy (one 30 GB file at a time in /tmp, delete after use) to compute training-scenario annual truth at 192x288 in a few hours with under 8.5 GB RAM. Reimplement it with our own code and the official index functions, then use the result as leave-one-SSP-out truth. Notebook 6's setup already computes such truth per band; this script computes it for all cells in one pass.
  2. The idea of saving annual truth, thresholds and forcings as three small npz files so every experiment starts from them.
  3. Nothing from its output should be treated as ground truth until regression-tested.

---

## What to borrow (ranked)

1. Native-resolution fitted pattern-scaling coefficients (notebook 6): 0.0379 to 0.1108 at 8 members on SSP3-7.0 (368-cell sample); supported by notebook 3's lite-versus-full evidence (lite +0.19 local against -0.46 leaderboard; full-res title score 0.03368). Highest measured single gain.
2. Distributional (quantile) template mapping with GMST-matched templates and shared template days (notebook 4), plus precipitation shape morphing (notebook 6: 0.1326 to 0.1399 at 24 members, all precipitation indices improve) and a temperature variance response (+0.0083 native, +0.0086 lite). Combine the two families rather than choosing one.
3. Large members count (notebook 6: 8 to 24 to 53 members gives 0.1108 to 0.1326 to 0.1445; notebook 2: 0.1681 at 16 and 0.1817 at 64 members on SSP3-7.0, but leaderboard 0.02852 and 0.03070 for 32 and 64 members). Members help in validation; use 50 or more but do not expect the validation gain on the leaderboard.
4. Official index code in the final path and a regression test on real daily fields (notebooks 6 and 7). The CWD boundary defect (`>= 1` against official `> 1`) is present in notebooks 1, 3, 4, 8 and 9; check it first in any code we adapt.
5. Validation harness: 3-fold leave-one-SSP-out on the full-res land grid (notebook 1) with the embedded official AR6 mask (notebooks 3, 6 and 8) and stratified spatial sampling (8 cells per region, notebook 6) for speed. Expect leaderboard scores much lower than validation scores; calibrate against known leaderboard points (0.02852, 0.03070, 0.03368).
6. Aerosol residual component (notebook 1, and two principal components in notebook 4) as the only handle on the SSP2-4.5 specific aerosol path. No notebook in this batch measures the aerosol term's benefit on its own, so it is unproven.
7. Engineering: band-wise streaming at full resolution with checkpoints (notebook 4), int16/float16 caches (notebooks 1, 3), file-major staging in /tmp (notebook 9), batching members as independent columns in the official code (notebook 6), December-30 end of the 2100 target year (notebook 6), source-hash cache keys (notebook 7).
8. Methodological hygiene: preregistered single-hypothesis screens with truncated CRPS (notebook 2). Its negative finding (quadratic GHG features do not help) saves us a try.

Do not borrow or use: the `dtdoww/climx-full-resolution-data` dataset and the "truth extractor" outputs without verification (notebook 9); any lite-grid method (notebooks 3 and 4 show -0.46 and -0.45 on the leaderboard); the "SOTA" claims of notebook 8; notebook 5 beyond submission-format checks.

Open gaps in this batch: no notebook shows a stored leaderboard run log; all scores quoted are titles, markdown, or embedded JSON. The gap between validation (0.14 to 0.18 on SSP3-7.0) and leaderboard (0.03 to 0.08 for the template family) is unexplained by these notebooks; the top cluster (0.107 to 0.125) is not represented in this batch.
