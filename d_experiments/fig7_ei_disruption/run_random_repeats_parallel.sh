#!/usr/bin/env bash
# Three parallel random within-class knockouts (one process per seed group). Logs under logs/.
#
# Full rerun (ignore cached metrics):
#   ./run_random_repeats_parallel.sh --no-skip-existing
#
# Other flags are forwarded to every worker (e.g. --tag, --repeats, --checkpoint).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
cd "$ROOT"

TAG="${TAG:-velocity_pca_ei_short_until_go velocity_cue_ei_short_until_go}"
read -r -a TAG_ARR <<<"$TAG"
TAG_ARGS=(--tags "${TAG_ARR[@]}")
EXTRA=("$@")

start() {
  local log=$1
  shift
  # run_random_repeats.py is a thin wrapper; run_dose.py flags work the same.
  nohup uv run python run_dose.py "${TAG_ARGS[@]}" --skip-ladder --skip-decode "$@" "${EXTRA[@]}" >"$LOGDIR/$log" 2>&1 &
  echo "started $log pid=$!"
}

start random_repeats_w1_seeds43-46.log --seeds 43 44 45 46
start random_repeats_w2_seeds47-49.log --seeds 47 48 49
start random_repeats_w3_seeds50-52.log --seeds 50 51 52

echo "Monitor: pgrep -af 'run_dose.py.*skip-ladder'"
