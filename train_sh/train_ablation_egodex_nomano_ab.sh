#!/usr/bin/env bash
set -euo pipefail

# Launch 1 arm of Pure EgoDex (0% MANO GT) A/B Ablation on 2x L40S GPUs.
# Usage:
#   ARM=opt1 CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29671 bash train_sh/train_ablation_egodex_nomano_ab.sh
#   ARM=opt2 CUDA_VISIBLE_DEVICES=2,3 MASTER_PORT=29672 bash train_sh/train_ablation_egodex_nomano_ab.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
ARM="${ARM:-opt1}"
TRAIN_SEED="${TRAIN_SEED:-42}"
NUM_GPUS="${NUM_GPUS:-2}"
BATCH_SIZE="${BATCH_SIZE:-24}"
ACCUM_STEPS="${ACCUM_STEPS:-2}"
NUM_WORKERS="${NUM_WORKERS:-6}"
MAX_STEPS="${MAX_STEPS:-80000}"

case "$ARM" in
  opt1|mask5)
    EXP_NAME="ablation_egodex_nomano_opt1_mask5"
    DEFAULT_PORT=29671
    DEFAULT_GPUS="0,1"
    MODE_DESC="Option 1 (mask_knuckles_5, wrist 0 anchor)"
    ;;
  opt2|pip6)
    EXP_NAME="ablation_egodex_nomano_opt2_pip6"
    DEFAULT_PORT=29672
    DEFAULT_GPUS="2,3"
    MODE_DESC="Option 2 (mask_palm_6_pip_center, 4-PIP mean anchor)"
    ;;
  r2_betas|opt2_betas)
    EXP_NAME="ablation_egodex_nomano_r2_opt2_betas"
    DEFAULT_PORT=29671
    DEFAULT_GPUS="0,1"
    MODE_DESC="Round 2 Arm A: Option 2 + non-MANO betas L2 prior (0.0005)"
    ;;
  r2_bone|opt2_betas_bone)
    EXP_NAME="ablation_egodex_nomano_r2_opt2_betas_bone"
    DEFAULT_PORT=29672
    DEFAULT_GPUS="2,3"
    MODE_DESC="Round 2 Arm B: Option 2 + betas L2 prior + distal finger bone & pinch losses"
    ;;
  r3_bbx15x|opt2_betas_bone_bbx15x)
    EXP_NAME="ablation_egodex_nomano_r3_opt2_betas_bone_bbx15x"
    DEFAULT_PORT=29672
    DEFAULT_GPUS="2,3"
    MODE_DESC="Round 3: Option 2 + betas L2 prior + distal finger bone + V6 1.5x sidecar bbox unification"
    ;;
  multi_xyz|xyz_k)
    EXP_NAME="exp_multi_object_xyz_k_slots"
    DEFAULT_PORT=29671
    DEFAULT_GPUS="0,1"
    BATCH_SIZE="${MULTI_XYZ_BATCH_SIZE:-20}"
    MODE_DESC="Multi-Object 3D XYZ (* K slots) append_text_xyz injection on TACO+HOT3D+OakInk2"
    ;;
  *)
    echo "Unknown ARM=${ARM} (expected opt1, opt2, r2_betas, r2_bone, or multi_xyz)" >&2
    exit 1
    ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEFAULT_GPUS}"
MASTER_PORT="${MASTER_PORT:-$DEFAULT_PORT}"
RUN_NAME="${RUN_NAME:-${EXP_NAME}_${MAX_STEPS}steps_seed${TRAIN_SEED}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/${RUN_NAME}}"
MIRROR_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/${RUN_NAME}"
mkdir -p "$OUTPUT_ROOT" "$MIRROR_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export GENHAND_DATASET_INDEX_CACHE_DIR="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices"
export MPLCONFIGDIR="/tmp/matplotlib_${ARM}"

TRAIN_ARGS=(
  --exp "$EXP_NAME"
  --run-name "$RUN_NAME"
  --note "Pure EgoDex (0% MANO GT) A/B Ablation: ${MODE_DESC} + 9.6cm transl_c wrist fix; Zero-Shot HOT3D MANO val; 2xL40S x${BATCH_SIZE} xaccum${ACCUM_STEPS}"
  --seed "$TRAIN_SEED"
  --no-load-llm
  --batch-size "$BATCH_SIZE"
  --accumulate-grad-batches "$ACCUM_STEPS"
  --num-workers "$NUM_WORKERS"
  --max-steps "$MAX_STEPS"
  --bucket-size 0
  --devices "$NUM_GPUS"
  --batching-mode sequence
  --output-root "$OUTPUT_ROOT"
  --save-final-checkpoint
)

if [[ -z "${CKPT_PATH:-}" && -d "${OUTPUT_ROOT}/runs" ]]; then
  LATEST_CKPT="$(find "${OUTPUT_ROOT}/runs" -path '*/checkpoints/*.ckpt' -o -path '*/checkpoints/recovery/*.ckpt' 2>/dev/null | xargs -r ls -1t 2>/dev/null | head -n 1 || true)"
  if [[ -n "${LATEST_CKPT}" && -f "${LATEST_CKPT}" ]]; then
    echo "[auto-resume] resuming from checkpoint: ${LATEST_CKPT}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
    TRAIN_ARGS+=(--ckpt-path "$LATEST_CKPT")
  elif [[ -n "${WEIGHTS_ONLY_CKPT_PATH:-}" && -f "${WEIGHTS_ONLY_CKPT_PATH}" ]]; then
    echo "[warm-start] loading weights-only checkpoint: ${WEIGHTS_ONLY_CKPT_PATH}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
    TRAIN_ARGS+=(--weights-only-ckpt-path "$WEIGHTS_ONLY_CKPT_PATH")
  fi
elif [[ -z "${CKPT_PATH:-}" && -n "${WEIGHTS_ONLY_CKPT_PATH:-}" && -f "${WEIGHTS_ONLY_CKPT_PATH}" ]]; then
  echo "[warm-start] loading weights-only checkpoint: ${WEIGHTS_ONLY_CKPT_PATH}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
  TRAIN_ARGS+=(--weights-only-ckpt-path "$WEIGHTS_ONLY_CKPT_PATH")
fi

echo "[launch] ARM=${ARM} GPUS=${CUDA_VISIBLE_DEVICES} PORT=${MASTER_PORT} OUTPUT_ROOT=${OUTPUT_ROOT} MIRROR_DIR=${MIRROR_DIR}" | tee -a "${MIRROR_DIR}/worker_launch.txt"

exec "$PYTHON_BIN" -m torch.distributed.run \
  --master_port="$MASTER_PORT" \
  --nproc_per_node="$NUM_GPUS" \
  script/train_minimal.py "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${MIRROR_DIR}/console.log"
