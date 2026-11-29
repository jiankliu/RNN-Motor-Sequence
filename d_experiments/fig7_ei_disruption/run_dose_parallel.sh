#!/usr/bin/env bash
# Six parallel dose pipelines (one process per seed group). Both velocity EI tags.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
cd "$ROOT"

TAGS=(velocity_pca_ei_short_until_go velocity_cue_ei_short_until_go)
TAG_ARGS=(--tags "${TAGS[@]}")

start() {
  local log=$1
  shift
  nohup uv run python run_dose.py "${TAG_ARGS[@]}" "$@" >"$LOGDIR/$log" 2>&1 &
  echo "started $log pid=$!"
}

start run_dose_w1_seeds43-44.log --seeds 43 44
start run_dose_w2_seeds45-46.log --seeds 45 46
start run_dose_w3_seeds47-48.log --seeds 47 48
start run_dose_w4_seeds49-50.log --seeds 49 50
start run_dose_w5_seed51.log --seeds 51
start run_dose_w6_seed52.log --seeds 52

echo "Monitor: pgrep -af 'python run_dose.py'"
