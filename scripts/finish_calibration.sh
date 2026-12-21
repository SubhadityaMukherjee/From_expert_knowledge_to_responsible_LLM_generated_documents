#!/usr/bin/env bash
# Finish judge calibration once both expert sheets are filled:
# validate -> import (agreement stats + docs/tables/judge_calibration.tex) -> commit.
#
# The experts' returned files must be saved over the originals (same names):
#   data/calibration/sample_expert1.csv
#   data/calibration/sample_expert2.csv
#
# Usage:
#   scripts/finish_calibration.sh          # one-shot: import + commit if ready, else explain
#   scripts/finish_calibration.sh --wait   # poll every 60s until both sheets are ready
set -euo pipefail
cd "$(dirname "$0")/.."

SHEETS=(data/calibration/sample_expert1.csv data/calibration/sample_expert2.csv)

filled() {
  uv run python -I - "${SHEETS[@]}" <<'PY'
import sys
import pandas as pd

sys.path.insert(0, "src")
from etd_hub.calibrate import DIMENSIONS

ok = True
for p in sys.argv[1:]:
    try:
        df = pd.read_csv(p)
    except FileNotFoundError:
        ok = False
        continue
    if len(df) == 0 or df[DIMENSIONS].isna().any().any():
        ok = False
print("ready" if ok else "waiting")
PY
}

if [ "$(filled)" != "ready" ]; then
  if [ "${1:-}" = "--wait" ]; then
    echo "waiting for both expert sheets to be filled (checking every 60s)..."
    until [ "$(filled)" = "ready" ]; do sleep 60; done
  else
    echo "expert sheets not filled yet: ${SHEETS[*]}"
    echo "fill all five score columns in both, then re-run (or pass --wait)."
    exit 1
  fi
fi

uv run etd-hub calibrate --import

git add docs/tables/judge_calibration.tex
git diff --cached --quiet || git commit -m "Judge calibration: agreement table from the experts' blind scores"
echo "calibration finished and committed."
