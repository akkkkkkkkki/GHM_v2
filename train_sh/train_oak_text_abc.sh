#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TRAIN_SEED=42 NUM_GPUS=8 BATCH_SIZE=16 ACCUM_STEPS=1
for arm in a b c; do
  export EXP_NAME="oak_text_abc_${arm}"
  export RUN_NAME="${EXP_NAME}_4k_seed42"
  echo "[OakInk2] $RUN_NAME"
  bash train_sh/train_sop_canary.sh --arm a --max-steps 4000 "$@"
done
