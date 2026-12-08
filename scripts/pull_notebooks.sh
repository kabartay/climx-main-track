#!/usr/bin/env bash
# Pull public notebook sources (and optionally their outputs) into refs/notebooks/.
# Read them as text only; never execute downloaded code locally.
#
# Usage: scripts/pull_notebooks.sh [--output] owner/slug [owner/slug ...]
set -u
cd "$(dirname "$0")/.."
want_output=0
if [ "${1:-}" = "--output" ]; then want_output=1; shift; fi
for k in "$@"; do
  d="refs/notebooks/$(echo "$k" | tr '/' '_')"
  mkdir -p "$d"
  kaggle kernels pull "$k" -p "$d" -m >/dev/null 2>&1 || echo "FAIL source $k"
  if [ "$want_output" = 1 ]; then
    mkdir -p "$d/output"
    kaggle kernels output "$k" -p "$d/output" >/dev/null 2>&1 || echo "FAIL output $k"
  fi
done
