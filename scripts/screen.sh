#!/usr/bin/env bash
# Run scripts/validate.py on all three folds and print one summary line per fold plus the mean.
# Usage: scripts/screen.sh <tag> [validate.py options...]
set -u
cd "$(dirname "$0")/.."
tag=$1; shift
for hold in ssp126 ssp370 ssp585; do
  .venv/bin/python -W ignore scripts/validate.py --hold "$hold" --tag "$tag" "$@" > "logs/validate_${tag}_${hold}.log" 2>&1 || echo "FAILED $hold"
done
.venv/bin/python - "$tag" <<'PY'
import json, sys
from pathlib import Path
tag = sys.argv[1]
rows = [json.loads((Path("runs/validate") / f"{tag}__{h}.json").read_text())["scores"] for h in ("ssp126", "ssp370", "ssp585")]
t = [r["score"] for r in rows]
temp = ["FD","SU","ID","TR","GSL","TXx","TNn","WSDI","CSDI"]; prec = ["Rx5day","CDD","CWD","R95p","SDII","R10mm"]
mt = [sum(r[k] for k in temp)/len(temp) for r in rows]; mp = [sum(r[k] for k in prec)/len(prec) for r in rows]
print(f"{tag:24s} 126 {t[0]:.4f} 370 {t[1]:.4f} 585 {t[2]:.4f} mean {sum(t)/3:.4f} | temp {sum(mt)/3:.4f} prec {sum(mp)/3:+.4f}")
PY
