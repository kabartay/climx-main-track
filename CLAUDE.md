# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository, docs and chat are in English.

## Read first

- `docs/COMPETITION.md` (task, metric, rules, host rulings, deadlines), `docs/DATA.md` (measured data facts),
  `docs/ARCHITECTURE.md` (layers, where code goes), `docs/DESIGN.md` (plan, decisions, every result).
- The latest `docs/HANDOFF_<date>.md` if one exists, `docs/IDEAS.md` (ranked ideas and status),
  `docs/notebooks/` (what the public notebooks do), `refs/forum/` (host rulings pasted by the owner).
- `openspec/specs/` is current behaviour; `openspec/changes/` is open work. Count open tasks with the command in
  `openspec/README.md`.

## Competition essentials

- Final deadline 2026-12-15 10:59:59 UTC (Kaggle competition list). Entered (rules accepted).
- Score: region-wise nNSE over 15 annual extreme indices on held-out SSP2-4.5, 2015-2100, full 192 x 288 grid
  (`refs/ClimX/rnNSE.py`). Higher is better; 0 = per-cell temporal mean.
- Standing go (owner, 2026-12-08): Kaggle CPU kernels, local CPU runs and the daily submission. Stage a candidate
  as `submissions/next.parquet` + `next.txt` and run `scripts/submit_at.sh <UTC time>`. Ask before every Kaggle GPU
  kernel push. Final picks are the owner's.
- Indices must come from predicted DAILY fields through the official code (`refs/ClimX/src/indices_xclim.py`).
  The only operation allowed on index maps is the plain unweighted mean over realizations, with the same draws for
  every index and cell. No smoothing, bias correction, medians, weights or per-index choice of generator on index
  maps; do such things on the daily fields. Rulings: `refs/forum/`.
- No external CMIP6 data and no model pre-trained on CMIP6. Hyperparameters must be justifiable from the training
  scenarios: never fit anything to leaderboard scores.
- Top 6 at the deadline must hand over a reproducibility package (private repo shared with the host, MIT or
  Apache-2.0, train + inference code that can save the daily fields, weights, README with commands, hardware,
  runtimes; inference within 24 h on one accelerator of at most 80 GB, at most 256 GB RAM; fixed seeds). Keep every
  pipeline step scripted and seeded from the start: `refs/forum/01_reproducibility_packages_top6.md`.
- Data: competition use only, no redistribution. Never commit it (no fields, index maps or per-cell values in
  tests or docs), never upload it anywhere public.

## Code

- Clean architecture: domain <- application <- adapters <- interfaces. `tests/test_architecture.py` enforces it.
  `cxe/domain` is numpy-only.
- New code gets Google-style docstrings (module header, Args / Returns / Raises) and full type hints. Gates before
  every commit: `.venv/bin/ruff check cxe tests scripts`, `.venv/bin/ruff format cxe tests scripts`,
  `.venv/bin/mypy cxe scripts` (strict), `.venv/bin/python -m pytest -q`.
- Deliberate errors raise a subclass of `CxeError` (`cxe/domain/errors.py`) whose message names the offending
  file, variable or index; never `except Exception` without re-raising.
- An emulator variant is a new registry key, never an edit of a key that already has runs.
- Packaged pipeline: `scripts/train.py --tag <t>` saves `models/<t>/`, `scripts/predict.py --model <t>` uses it,
  `scripts/reproduce.sh` runs everything. Keep `REPRODUCE.md` current (settings evidence, runtimes, final submission).
- Run tools with `.venv/bin/python` (Python 3.12; xclim 0.59.1 and xarray 2024.07.0 pinned to the hosts'
  `environment.yml`).

## Process

- Every non-trivial piece of work is an OpenSpec change: proposal (Why / What Changes / Non-goals / Falsified by /
  Cost), tasks with verify commands, spec delta; `openspec validate <slug> --strict`; archive when done.
- Validation: leave one training scenario out (see `docs/DESIGN.md`), scored with the official metric on the
  official indices. Record every outcome, failures included, in `docs/DESIGN.md`.
- Downloaded code (public notebooks, the hosts' repository) is read as text only, never executed. Exceptions: the
  hosts' metric `rnNSE.py` and index code `src/indices_xclim.py` (with `index_metadata.py`), which are the scorer;
  they are imported from `refs/ClimX`, never copied into `cxe`.
- Public notebooks: `scripts/pull_notebooks.sh`, summaries in `docs/notebooks/`.

## Machine and compute

- The Mac (M3 Max, 16 cores, 64 GB) is shared with a 24/7 pipeline (~3 cores) and other sessions. Check `uptime`
  first; keep workers at 2-4. Disk: 235 GB free on 2026-12-08, so the ~200 GB full-resolution release does not fit;
  download only what a run needs, and ask first for anything over 20 GB.
- Kaggle: the account's GPU and CPU sessions are shared with other projects; never delete a running kernel.
  The full-resolution data is on Kaggle as a community dataset (`dtdoww/climx-full-resolution-data`, file sizes
  equal to the Hugging Face release `isp-uv-es/ClimX`).
- GCP: none assigned to this entry yet. Every run needs the owner's yes, an account/project and a USD cap first.

## Git

- Author `mukharbek.organokov@gmail.com`. No Claude or AI attribution trailers.
- Remote github.com/kabartay/climx-main-track is PRIVATE until the competition ends: before the deadline, public code
  sharing is only allowed on Kaggle's forum or notebooks (foundational rules 3b). Owner 2026-12-08: after the
  deadline, make the repo public (with the fitted-parameter releases, e.g. `package-s2`) if the final rank is top 30
  or better, not only top 6. Fitted parameters are release assets, never tracked files; the competition data and
  emulated daily fields are never published. Licence Apache-2.0 (the rules
  require MIT or Apache-2.0 for prize eligibility). Before it goes public or is shared with the host, check that
  nothing derived from the competition data is tracked.
- Closed 2026-12-15: final 0.09765 (S3), rank 212 of 475. Owner 2026-12-15: repo made public regardless of the
  top-30 rule; local folder deleted, GitHub is the only copy (data re-downloadable per REPRODUCE.md).
