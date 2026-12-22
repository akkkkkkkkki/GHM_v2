#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP_NAME="${EXP_NAME:-step2a_full_big_puregen_nowrist}"
export RUN_NAME="${RUN_NAME:-step2a_cont50k_fullbig_150k_seed42}"
export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/step2a_warm380k_puregen_nowrist_50k_seed42/final_weights_only.ckpt}"
export LR="${LR:-5e-5}"
export MAX_STEPS="${MAX_STEPS:-150000}"
export MASTER_PORT="${MASTER_PORT:-29637}"
exec bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a "$@"
