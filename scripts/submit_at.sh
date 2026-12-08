#!/usr/bin/env bash
# Submit the staged candidate once the UTC day rolls over (Kaggle allows one ClimX submission a day).
# Usage: scripts/submit_at.sh <UTC time, e.g. 2026-12-09T00:05:00Z>
# Submits submissions/next.parquet with the message in submissions/next.txt, then renames them to
# submissions/submitted_<UTC date>.{parquet,txt} so a candidate is never sent twice.
set -u
cd "$(dirname "$0")/.."
target=$(date -j -u -f "%Y-%m-%dT%H:%M:%SZ" "$1" +%s)
while [ "$(date -u +%s)" -lt "$target" ]; do sleep 30; done
if [ ! -f submissions/next.parquet ] || [ ! -f submissions/next.txt ]; then
  echo "$(date -u) nothing staged"; exit 1
fi
msg=$(cat submissions/next.txt)
kaggle competitions submit climx-main-track -f submissions/next.parquet -m "$msg" 2>&1 | grep -v outdated
stamp=$(date -u +%Y%m%d)
mv submissions/next.parquet "submissions/submitted_${stamp}.parquet"
mv submissions/next.txt "submissions/submitted_${stamp}.txt"
echo "$(date -u) submitted: $msg"
