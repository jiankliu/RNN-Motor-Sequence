#!/bin/bash
# One GPU job for a single velocity model. The login-node submit script sets ARCH, INPUT, and REPO.
# Set the Slurm account on the sbatch command line (see submit_velocity.sh). Do not put site credentials here.
#SBATCH --job-name=drnn_velocity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00

set -euo pipefail

REPO="${REPO:?set REPO to the repository root}"
ARCH="${ARCH:?set ARCH to rnn or ei}"
INPUT="${INPUT:?set INPUT to cue or pca}"

export REPO
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$REPO/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO/.uv-cache}"
export TMPDIR="${TMPDIR:-$REPO/.tmp}"
unset VIRTUAL_ENV

mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
cd "$REPO"

echo "[sbatch] arch=$ARCH input=$INPUT job=${SLURM_JOB_ID:-local} $(date -Is)"
bash "$REPO/b_train_scripts/b_train_scripts/run_velocity.sh" --arch "$ARCH" --input "$INPUT"
echo "[sbatch] done $(date -Is)"
