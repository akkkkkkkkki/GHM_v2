#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP_NAME="${EXP_NAME:-step2a_stage2_rebal50_notext_coarse}"
export RUN_NAME="${RUN_NAME:-step2a_stage2_rebal50_notext_coarse_30k_seed42}"

# Default warm-start from Route-A 100k milestone checkpoint
if [[ -z "${WEIGHTS_ONLY_CKPT_PATH:-}" ]]; then
  CONT_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/step2a_cont50k_fullbig_150k_seed42"
  if [[ -f "${CONT_DIR}/milestones/step00100000_weights_only.ckpt" ]]; then
    WEIGHTS_ONLY_CKPT_PATH="${CONT_DIR}/milestones/step00100000_weights_only.ckpt"
  elif [[ -f "${CONT_DIR}/final_weights_only.ckpt" ]]; then
    WEIGHTS_ONLY_CKPT_PATH="${CONT_DIR}/final_weights_only.ckpt"
  else
    WEIGHTS_ONLY_CKPT_PATH="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/step2a_warm380k_puregen_nowrist_50k_seed42/final_weights_only.ckpt"
  fi
  export WEIGHTS_ONLY_CKPT_PATH
fi

# Local L40S 2-GPU split (GPUs 0,1): 2 GPUs x batch 16 x accum 4 = global batch 128
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NUM_GPUS="${NUM_GPUS:-2}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export ACCUM_STEPS="${ACCUM_STEPS:-4}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export LR="${LR:-5e-5}"
export MAX_STEPS="${MAX_STEPS:-30000}"
export MASTER_PORT="${MASTER_PORT:-29651}"
export NOTE="${NOTE:-Stage-2 rebalanced (~50:50) from Route-A 100k; XP=0.04 & EgoDex=0.12/0.30 with coarse captions stripped (force_no_text=true); 2xL40S x16 xaccum4 (global 128)}"

exec bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a "$@"
