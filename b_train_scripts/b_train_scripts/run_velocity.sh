#!/usr/bin/env bash
# Train one published velocity model at seed 44.
#
# Usage (from repo root):
#   bash b_train_scripts/b_train_scripts/run_velocity.sh --arch rnn --input cue
#   bash b_train_scripts/b_train_scripts/run_velocity.sh --arch rnn --input pca
#   bash b_train_scripts/b_train_scripts/run_velocity.sh --arch ei --input cue
#   bash b_train_scripts/b_train_scripts/run_velocity.sh --arch ei --input pca
#
# Defaults match the training CLIs. Override with env:
#   ALPHA BETA GAMMA LR EPOCHS PATIENCE SUB
# EI only: HIDDEN_SIZE EXCITATORY_FRACTION PV_FRACTION_OF_INHIBITORY
#          E_TO_E_INIT_PROB NO_SELF_RECURRENT NO_SOM_TO_SOM NO_PV_DIVISIVE
#          J_SPECTRAL_RADIUS_INIT

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ARCH=""
INPUT=""
FORCE=0
SEED=44
PRINT_CONFIG=0

usage() {
  echo "Usage: $0 --arch rnn|ei --input cue|pca [--seed N] [--force] [--print-config]" >&2
  echo "       Env: ALPHA BETA GAMMA LR EPOCHS PATIENCE SUB" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --input) INPUT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --print-config) PRINT_CONFIG=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$ARCH" != "rnn" && "$ARCH" != "ei" ]]; then
  echo "--arch must be rnn or ei" >&2
  exit 2
fi
if [[ "$INPUT" != "cue" && "$INPUT" != "pca" ]]; then
  echo "--input must be cue or pca" >&2
  exit 2
fi

if [[ "$ARCH" == "rnn" ]]; then
  TRAIN_PY="$REPO_ROOT/b_train_scripts/b_train_scripts/train_velocity_rnn.py"
  ALPHA="${ALPHA:-1}"
  BETA="${BETA:-0.01}"
  GAMMA="${GAMMA:-0.001}"
  LR="${LR:-2e-4}"
  EPOCHS="${EPOCHS:-5000}"
  PATIENCE="${PATIENCE:-300}"
  SUB="${SUB:-auto}"
  if [[ "$INPUT" == "cue" ]]; then
    TAG="velocity_cue_short_until_go"
  else
    TAG="velocity_pca_short_until_go"
  fi
else
  TRAIN_PY="$REPO_ROOT/b_train_scripts/b_train_scripts/train_velocity_ei.py"
  HIDDEN_SIZE="${HIDDEN_SIZE:-200}"
  EXCITATORY_FRACTION="${EXCITATORY_FRACTION:-0.6}"
  PV_FRACTION_OF_INHIBITORY="${PV_FRACTION_OF_INHIBITORY:-0.5}"
  E_TO_E_INIT_PROB="${E_TO_E_INIT_PROB:-0.3}"
  NO_SELF_RECURRENT="${NO_SELF_RECURRENT:-1}"
  NO_SOM_TO_SOM="${NO_SOM_TO_SOM:-0}"
  NO_PV_DIVISIVE="${NO_PV_DIVISIVE:-0}"
  J_SPECTRAL_RADIUS_INIT="${J_SPECTRAL_RADIUS_INIT:-}"
  EPOCHS="${EPOCHS:-3000}"
  PATIENCE="${PATIENCE:-600}"
  LR="${LR:-5e-4}"
  GAMMA="${GAMMA:-0}"
  if [[ "$INPUT" == "cue" ]]; then
    ALPHA="${ALPHA:-1e-2}"
    BETA="${BETA:-8e-4}"
    TAG="velocity_cue_ei_short_until_go"
    SUB="${SUB:-e2e03_a1e-2_b8e-4_g0_lr5e-4_noself}"
  else
    ALPHA="${ALPHA:-1e-3}"
    BETA="${BETA:-1e-2}"
    TAG="velocity_pca_ei_short_until_go"
    SUB="${SUB:-e2e03_a1e-3_b1e-2_g0_lr5e-4_noself}"
  fi
fi

CKPT_NAME="best_${TAG}.pth"

reg_slug() {
  python3 - "$1" <<'PY'
import math
import sys

v = float(sys.argv[1])
if abs(v) < 1e-15:
    print("0")
    sys.exit(0)
exp = int(math.floor(math.log10(abs(v))))
coeff = v / (10 ** exp)
if abs(coeff - round(coeff)) < 1e-9:
    coeff_s = str(int(round(coeff)))
else:
    coeff_s = f"{coeff:g}"
if exp == 0:
    print(coeff_s)
else:
    print(f"{coeff_s}e{exp}")
PY
}

if [[ "$SUB" == "auto" || -z "$SUB" ]]; then
  a_slug="$(reg_slug "$ALPHA")"
  b_slug="$(reg_slug "$BETA")"
  g_slug="$(reg_slug "$GAMMA")"
  lr_slug="$(reg_slug "$LR")"
  if [[ "$ARCH" == "ei" ]]; then
    noself_part=""
    [[ "$NO_SELF_RECURRENT" == "1" ]] && noself_part="_noself"
    SUB="e2e03_a${a_slug}_b${b_slug}_g${g_slug}_lr${lr_slug}_e60_pv50_decouple${noself_part}"
  else
    SUB="a${a_slug}_b${b_slug}_g${g_slug}_lr${lr_slug}"
  fi
fi

if [[ "$PRINT_CONFIG" -eq 1 ]]; then
  printf 'ARCH=%q\nINPUT=%q\nSUB=%q\nTAG=%q\nSEED=%q\n' "$ARCH" "$INPUT" "$SUB" "$TAG" "$SEED"
  exit 0
fi

if [[ ! -f "$REPO_ROOT/a_data/condition_map.csv" ]]; then
  echo "Missing a_data/condition_map.csv. Run generate_datasets.py first." >&2
  exit 1
fi

last_history_epoch() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.is_file():
    print(-1)
    sys.exit(0)
data = json.loads(p.read_text(encoding="utf-8"))
recs = data.get("epochs") or data.get("epoch_records") or []
if recs and isinstance(recs[0], dict):
    vals = [r.get("epoch", r.get("epoch_idx")) for r in recs]
    vals = [int(e) for e in vals if e is not None]
    print(max(vals) if vals else -1)
else:
    print(-1)
PY
}

run_dir="$REPO_ROOT/c_outputs/$TAG/$SUB/seed_$(printf '%04d' "$SEED")"
if [[ "$FORCE" -eq 0 && -f "$run_dir/seed_summary.json" ]]; then
  last="$(last_history_epoch "$run_dir/${TAG}_history.json")"
  if [[ "$last" -ge $((EPOCHS - 1)) ]]; then
    echo "[skip] $ARCH $INPUT seed $SEED (already >= $EPOCHS epochs)"
    exit 0
  fi
fi

resume_args=()
if [[ -f "$run_dir/$CKPT_NAME" ]]; then
  resume_args+=(--resume)
fi

extra_args=()
if [[ "$ARCH" == "ei" ]]; then
  extra_args+=(
    --hidden-size "$HIDDEN_SIZE"
    --e-to-e-init-prob "$E_TO_E_INIT_PROB"
    --excitatory-fraction "$EXCITATORY_FRACTION"
    --pv-fraction-of-inhibitory "$PV_FRACTION_OF_INHIBITORY"
  )
  [[ "$NO_SELF_RECURRENT" == "1" ]] && extra_args+=(--no-self-recurrent)
  [[ "$NO_SOM_TO_SOM" == "1" ]] && extra_args+=(--no-som-to-som)
  [[ "$NO_PV_DIVISIVE" == "1" ]] && extra_args+=(--no-pv-divisive)
  if [[ -n "${J_SPECTRAL_RADIUS_INIT:-}" ]]; then
    extra_args+=(--j-spectral-radius-init "$J_SPECTRAL_RADIUS_INIT")
  fi
fi

log="$REPO_ROOT/c_outputs/$TAG/$SUB/train_logs/${TAG}_seed_$(printf '%04d' "$SEED").log"
mkdir -p "$(dirname "$log")" "$run_dir"

echo "=== $ARCH $INPUT | SUB=$SUB | seed=$SEED | epochs=$EPOCHS | lr=$LR $(date -Is) ===" | tee -a "$log"
echo "run_dir=$run_dir" | tee -a "$log"

uv run python "$TRAIN_PY" \
  --input-mode "$INPUT" \
  --seed "$SEED" \
  --run-dir "$run_dir" \
  --epochs "$EPOCHS" \
  --cca-interval 10 \
  --lr "$LR" \
  --alpha "$ALPHA" \
  --beta "$BETA" \
  --gamma "$GAMMA" \
  --early-stopping-patience "$PATIENCE" \
  "${extra_args[@]}" \
  "${resume_args[@]}" \
  >>"$log" 2>&1

echo "[done] $run_dir $(date -Is)" | tee -a "$log"
