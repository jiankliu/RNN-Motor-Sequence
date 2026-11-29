#!/usr/bin/env bash
# Finish seed 46 only: three workers split by --k-values (disjoint slugs, safe in parallel).
#
# After all three exit, refresh summary_dose.json (merge is sequential):
#   uv run python run_dose.py --tag velocity_ei_until_go --skip-ladder --skip-decode --seeds 46
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
cd "$ROOT"

TAG="${TAG:-velocity_ei_until_go}"
EXTRA=("$@")

start() {
  local log=$1
  shift
  nohup uv run python run_dose.py --tag "$TAG" --skip-ladder --skip-decode --seeds 46 "$@" "${EXTRA[@]}" >"$LOGDIR/$log" 2>&1 &
  echo "started $log pid=$!"
}

start random_repeats_seed46_k12.log --k-values 1 2
start random_repeats_seed46_k34.log --k-values 3 4
start random_repeats_seed46_k5.log --k-values 5

echo "Monitor: pgrep -af 'run_dose.py.*--seeds 46'"
