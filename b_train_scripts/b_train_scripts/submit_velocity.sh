#!/usr/bin/env bash
# Submit one Slurm GPU job for seed 44. Run this on the login node, not inside a job.
#
#   SLURM_ACCOUNT=my-account bash b_train_scripts/b_train_scripts/submit_velocity.sh --arch ei --input cue
#
# Optional: QOS, REPO, and any training env vars accepted by run_velocity.sh.

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "submit_velocity.sh runs on the login node only." >&2
  exit 1
fi

ARCH=""
INPUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --input) INPUT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: SLURM_ACCOUNT=... $0 --arch rnn|ei --input cue|pca" >&2
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
  echo "Set SLURM_ACCOUNT to your cluster account." >&2
  exit 2
fi

_script="${BASH_SOURCE[0]}"
if command -v realpath >/dev/null 2>&1; then
  _script="$(realpath "$_script")"
fi
_script_dir="$(cd "$(dirname "$_script")" && pwd)"
if [[ -n "${REPO:-}" ]]; then
  REPO_ROOT="$(cd "$REPO" && pwd)"
else
  REPO_ROOT="$(cd "$_script_dir/../.." && pwd)"
fi

RUN_SH="$REPO_ROOT/b_train_scripts/b_train_scripts/run_velocity.sh"
SBATCH_FILE="$REPO_ROOT/b_train_scripts/b_train_scripts/sbatch_velocity.sbatch"
eval "$(bash "$RUN_SH" --arch "$ARCH" --input "$INPUT" --print-config)"

LOG_DIR="$REPO_ROOT/c_outputs/$TAG/$SUB/slurm_logs"
mkdir -p "$LOG_DIR"

sbatch_args=(
  --account="$SLURM_ACCOUNT"
  --output="${LOG_DIR}/${ARCH}_${INPUT}_%j.out"
  --export=ALL,REPO="$REPO_ROOT",ARCH="$ARCH",INPUT="$INPUT"
)
if [[ -n "${QOS:-}" ]]; then
  sbatch_args+=(--qos="$QOS")
fi

job_id="$(sbatch "${sbatch_args[@]}" "$SBATCH_FILE" | awk '{print $NF}')"
echo "Submitted job $job_id (arch=$ARCH input=$INPUT seed=$SEED)"
echo "SUB=$SUB"
echo "Logs: $LOG_DIR/"
