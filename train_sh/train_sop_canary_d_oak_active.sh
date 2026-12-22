#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export EXP_NAME=sop_canary_d_oak_active_v3
export RUN_NAME=sop_canary_d_oak_active_v3a_20k_seed42
export TRAIN_SEED=42
exec bash train_sh/train_sop_canary.sh --arm d --num-gpus 8 --max-steps 20000 "$@"
