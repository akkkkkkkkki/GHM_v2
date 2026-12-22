#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP_NAME="${EXP_NAME:-step2a_full_big_puregen_nowrist_arctic_downweight}"
export RUN_NAME="${RUN_NAME:-step2a_arctic_downweight_50k_seed42}"

# Default warm-start: pick the latest completed/milestone checkpoint from NEW+ full16 run (or fallback to NEW 50k)
if [[ -z "${WEIGHTS_ONLY_CKPT_PATH:-}" ]]; then
  CONT_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/step2a_cont50k_fullbig_150k_seed42"
  if [[ -f "${CONT_DIR}/final_weights_only.ckpt" ]]; then
    WEIGHTS_ONLY_CKPT_PATH="${CONT_DIR}/final_weights_only.ckpt"
  elif [[ -f "${CONT_DIR}/milestones/step00100000_weights_only.ckpt" ]]; then
    WEIGHTS_ONLY_CKPT_PATH="${CONT_DIR}/milestones/step00100000_weights_only.ckpt"
  elif [[ -f "${CONT_DIR}/milestones/step00050000_weights_only.ckpt" ]]; then
    WEIGHTS_ONLY_CKPT_PATH="${CONT_DIR}/milestones/step00050000_weights_only.ckpt"
  else
    WEIGHTS_ONLY_CKPT_PATH="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/step2a_warm380k_puregen_nowrist_50k_seed42/final_weights_only.ckpt"
  fi
  export WEIGHTS_ONLY_CKPT_PATH
fi

export LR="${LR:-5e-5}"
export MAX_STEPS="${MAX_STEPS:-50000}"
export MASTER_PORT="${MASTER_PORT:-29641}"
exec bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a "$@"
