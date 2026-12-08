#!/usr/bin/env bash
# End-to-end reproduction of the packaged submission: environment, data, training, inference, submission file.
# Usage: [THREADS=n] scripts/reproduce.sh [model tag, default s2] [parallel processes, default 3]
# THREADS: numba threads per inference process (default: CPU cores / processes); results do not depend on it.
# Needs: uv, git, curl, a Kaggle API token with the competition rules accepted, about 125 GB free disk during the
# download (each 33 GB release file is deleted after its land cells are extracted; 57 GB stay).
# See REPRODUCE.md for what each step does, runtimes and memory.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
tag=${1:-s2}
procs=${2:-3}

# 1. Environment (Python 3.12, versions pinned to the hosts' environment.yml where they matter).
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -q -r requirements-dev.txt -e .

# 2. The hosts' metric and index code (the AR6 land mask comes from it), pinned to the commit used.
if [ ! -d refs/ClimX ]; then
  git clone -q https://github.com/IPL-UV/ClimX.git refs/ClimX
  git -C refs/ClimX checkout -q 142de0941414cf4b113dd44d2187b46aa53b5ae2
fi

# 3. Kaggle (lite) data: driver inputs (annual GMST, GHG concentrations, SO2) and the sample submission.
if [ ! -f data/raw/sample_submission.parquet ]; then
  kaggle competitions download climx-main-track -p data/raw
  (cd data/raw && unzip -q climx-main-track.zip && rm climx-main-track.zip)
fi

# 4. Full-resolution daily fields from Hugging Face (isp-uv-es/ClimX), checked against refs/hf_full_sha256.txt;
#    only the land cells of tas/tasmax/tasmin/pr are kept.
.venv/bin/python scripts/data/fetch_full.py hist_train_1932_2014 train_ssp126 train_ssp370 train_ssp585

# 5. Training: driver, per-cell patterns, template draws -> models/<tag>/ (settings are the script defaults).
.venv/bin/python -W ignore scripts/train.py --tag "$tag"

# 6. Inference in parallel parts (resumable), then assembly into submissions/<tag>.parquet.
threads=${THREADS:-$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) / procs ))}
pids=()
for ((k = 0; k < procs; k++)); do
  NUMBA_NUM_THREADS=$threads .venv/bin/python -W ignore scripts/predict.py --model "$tag" --part "$k/$procs" \
    > "logs/predict_${tag}_part$k.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
.venv/bin/python -W ignore scripts/predict.py --model "$tag"
.venv/bin/python -c "
import pandas as pd, sys
from cxe.adapters.submission import check_submission
check_submission(pd.read_parquet(sys.argv[1])); print('submission ok:', sys.argv[1])
" "submissions/$tag.parquet"
