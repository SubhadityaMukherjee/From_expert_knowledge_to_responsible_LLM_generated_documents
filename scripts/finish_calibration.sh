#!/usr/bin/env bash
# Finish judge calibration once the human sheet is filled:
# validate -> import (agreement stats + docs/tables/judge_calibration.tex) -> commit.
#
# Pairing: E1 = the human rater's sheet (data/calibration/sample_expert1.csv,
# filled in place), E2 = the LLM rater sheet (data/calibration/sample_llm1.csv,
# written by `uv run etd-hub calibrate --llm-raters <deployment>`). E2 is a
# rerun of the judge model, so the J--E2 columns of the table measure judge
# self-consistency; the calibration evidence is J--E1 (judge vs the human).
#
# Usage:
#   scripts/finish_calibration.sh          # one-shot: import + commit if ready, else explain
#   scripts/finish_calibration.sh --wait   # poll every 60s until the human sheet is ready
set -euo pipefail
cd "$(dirname "$0")/.."

HUMAN=data/calibration/sample_expert1.csv
LLM=data/calibration/sample_llm1.csv

filled() {
  uv run python -I - "$HUMAN" "$LLM" <<'PY'
import sys
import pandas as pd

sys.path.insert(0, "src")
from etd_hub.calibrate import DIMENSIONS

human, llm = sys.argv[1], sys.argv[2]
try:
    df = pd.read_csv(human)
    ok = len(df) > 0 and not df[DIMENSIONS].isna().any().any()
except FileNotFoundError:
    ok = False
print("ready" if ok else "waiting")
PY
}

if [ ! -f "$LLM" ]; then
  echo "LLM rater sheet missing: $LLM"
  echo "create it first: uv run etd-hub calibrate --llm-raters <deployment>"
  exit 1
fi

if [ "$(filled)" != "ready" ]; then
  if [ "${1:-}" = "--wait" ]; then
    echo "waiting for the human sheet to be filled (checking every 60s): $HUMAN"
    until [ "$(filled)" = "ready" ]; do sleep 60; done
  else
    echo "human sheet not filled yet: $HUMAN"
    echo "fill all five score columns, then re-run (or pass --wait)."
    exit 1
  fi
fi

uv run etd-hub calibrate --import \
  --e1 "$HUMAN" --e2 "$LLM" \
  --rater-desc "one domain expert (E1) and an independent rerun of the judge model as the second rater (E2); the J--E2 columns therefore measure judge self-consistency, and the calibration evidence is J--E1"

git add docs/tables/judge_calibration.tex
git diff --cached --quiet || git commit -m "Judge calibration: agreement table (domain expert + judge rerun)"
echo "calibration finished and committed."
