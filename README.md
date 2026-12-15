# ClimX: extreme-aware climate model emulation (main track)

[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Types: mypy strict](https://img.shields.io/badge/types-mypy%20strict-informational.svg)

A personal entry to the Kaggle competition
[ClimX: Extreme-aware climate model emulation](https://www.kaggle.com/competitions/climx-main-track):
emulate the NorESM2-MM Earth system model's daily temperature and precipitation under the held-out SSP2-4.5
scenario (2015-2100, 192 x 288 grid) well enough that 15 annual extreme indices (TXx, TNn, SU, TR, FD, ID, WSDI,
CSDI, GSL, Rx5day, CDD, CWD, R95p, R10mm, SDII), computed with the hosts' official code, match the model's cell by
cell over time. Score: region-wise nNSE over AR6 land regions. Final deadline: 2026-12-15.

> **Status (2026-12-15, closed).** Analog emulator; final private score 0.09765 (S3), rank 212 of 475 teams;
> leave-one-SSP-out mean 0.1386. Submissions and decisions in
> [docs/DESIGN.md](docs/DESIGN.md). Reproduction (environment, data, training, inference, runtimes):
> [REPRODUCE.md](REPRODUCE.md).

## Quick start

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements-dev.txt -e .
kaggle competitions download climx-main-track -p data/raw && (cd data/raw && unzip -q climx-main-track.zip)
git clone --depth 1 https://github.com/IPL-UV/ClimX.git refs/ClimX   # official metric and index code
```

## Train and predict

```bash
scripts/reproduce.sh s2 3                                    # everything, see REPRODUCE.md
.venv/bin/python -W ignore scripts/train.py --tag s2         # fitted parameters -> models/s2/
.venv/bin/python -W ignore scripts/predict.py --model s2     # -> submissions/s2.parquet
```

## Code quality

```bash
.venv/bin/ruff check cxe tests scripts
.venv/bin/ruff format cxe tests scripts
.venv/bin/mypy cxe scripts
.venv/bin/python -m pytest -q
```

## Documentation

- [REPRODUCE.md](REPRODUCE.md): reproducibility package (commands, hardware, runtimes, method)
- [docs/COMPETITION.md](docs/COMPETITION.md): task, metric, rules and host rulings
- [docs/DATA.md](docs/DATA.md): measured data facts
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers and where code goes
- [docs/DESIGN.md](docs/DESIGN.md): plan, decisions and every result
- [docs/IDEAS.md](docs/IDEAS.md): ranked ideas
- [docs/notebooks/](docs/notebooks/): what the public notebooks do

## Licences and data

Code: Apache-2.0. The competition data is for competition use only and is never committed or redistributed.
The hosts' metric (`rnNSE.py`) and index code (`src/indices_xclim.py`) come from
[IPL-UV/ClimX](https://github.com/IPL-UV/ClimX) and are used from a local clone, not copied here.
