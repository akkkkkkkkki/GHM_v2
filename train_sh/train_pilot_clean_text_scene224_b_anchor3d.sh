#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
EXP_NAME="${EXP_NAME:-pilot_clean_text_scene224_b_anchor3d}"
TRAIN_SEED="${TRAIN_SEED:-42}"
RUN_NAME="${RUN_NAME:-${EXP_NAME}_seed${TRAIN_SEED}}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ACCUM_STEPS="${ACCUM_STEPS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-20000}"
MASTER_PORT="${MASTER_PORT:-29628}"

DRY_RUN="${DRY_RUN:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"
WARM_START_380K="${WARM_START_380K:-0}"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    --smoke)
      SMOKE_TEST=1
      ;;
    --warm-start-380k)
      WARM_START_380K=1
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

UNIVERSAL_380K_CKPT="/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt"
if [[ "$WARM_START_380K" == "1" ]]; then
  WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-$UNIVERSAL_380K_CKPT}"
  LR="${LR:-5e-5}"
  if [[ -z "${MAX_STEPS_SET:-}" && "${MAX_STEPS}" == "20000" ]]; then
    MAX_STEPS=10000
  fi
  if [[ "$RUN_NAME" == "${EXP_NAME}_seed${TRAIN_SEED}" ]]; then
    RUN_NAME="${EXP_NAME}_warm380k_seed${TRAIN_SEED}"
  fi
fi

if [[ -z "${OUTPUT_ROOT:-}" ]]; then
  shopt -s nullglob
  CANDIDATE_DIRS=(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang"
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang"
    /inspire/qb-ilm2/project/*/public
    /inspire/hdd/project/*/public
    /inspire/ssd/project/*/public
    /inspire/qb-ilm2/project/*/ky26130
    /inspire/hdd/project/*/ky26130
  )
  shopt -u nullglob
  for candidate_dir in "${CANDIDATE_DIRS[@]}"; do
    if [[ -d "$candidate_dir" && -w "$candidate_dir" ]]; then
      if [[ "$candidate_dir" == */public ]]; then
        OUTPUT_ROOT="${candidate_dir}/qiuyang/gen_hand_v2_outputs/${RUN_NAME}"
      else
        OUTPUT_ROOT="${candidate_dir}/gen_hand_v2_outputs/${RUN_NAME}"
      fi
      break
    fi
  done
  OUTPUT_ROOT="${OUTPUT_ROOT:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/${RUN_NAME}}"
fi
mkdir -p "$OUTPUT_ROOT"

MIRROR_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/${RUN_NAME}"
mkdir -p "$MIRROR_DIR"

if [[ -z "${CKPT_PATH:-}" && "${DRY_RUN}" != "1" && -d "${OUTPUT_ROOT}/runs" ]]; then
  LATEST_RECOVERY_CKPT="$(find "${OUTPUT_ROOT}/runs" -path '*/checkpoints/recovery/step*.ckpt' -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
  if [[ -n "${LATEST_RECOVERY_CKPT}" && -f "${LATEST_RECOVERY_CKPT}" ]]; then
    echo "[auto-resume] found recovery checkpoint: ${LATEST_RECOVERY_CKPT}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
    CKPT_PATH="${LATEST_RECOVERY_CKPT}"
    WEIGHTS_ONLY_CKPT_PATH=""
  fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-/tmp/ghm_v2_pilot_${MASTER_PORT}}"
mkdir -p "$TMPDIR"

export HOLOASSIST_NO_LATENTACT_TEST_ROOT="${HOLOASSIST_NO_LATENTACT_TEST_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915}"
export GENHAND_DATASET_INDEX_CACHE_DIR="${GENHAND_DATASET_INDEX_CACHE_DIR:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

TRAIN_ARGS=(
  --exp "$EXP_NAME"
  --run-name "$RUN_NAME"
  --note "${NOTE:-Option B: pilot_clean_text_bugfix + scene 224 + z>0 valid downsample + 3D patch anchor + 2D PE; seed=$TRAIN_SEED}"
  --seed "$TRAIN_SEED"
  --no-load-llm
  --batch-size "$BATCH_SIZE"
  --accumulate-grad-batches "$ACCUM_STEPS"
  --num-workers "$NUM_WORKERS"
  --max-steps "$MAX_STEPS"
  --bucket-size "${BUCKET_SIZE:-0}"
  --devices "$NUM_GPUS"
  --batching-mode sequence
  --output-root "$OUTPUT_ROOT"
  --save-final-checkpoint
  "${EXTRA_ARGS[@]}"
)

if [[ -n "${CKPT_PATH:-}" ]]; then
  TRAIN_ARGS+=(--ckpt-path "$CKPT_PATH")
elif [[ -n "${WEIGHTS_ONLY_CKPT_PATH:-}" ]]; then
  TRAIN_ARGS+=(--weights-only-ckpt-path "$WEIGHTS_ONLY_CKPT_PATH")
fi
if [[ -n "${LR:-}" ]]; then
  TRAIN_ARGS+=(--lr "$LR")
fi
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--max-epochs 1 --limit-train-batches 2 --limit-val-batches 0 --logger none)
fi

"$PYTHON_BIN" - "${TRAIN_ARGS[@]}" <<'PY'
from pathlib import Path
from script.train_minimal import build_cfg, parse_args, resolve_train_sources
from model.utils.recovery_checkpoint import build_recovery_checkpoint

args = parse_args()
cfg = build_cfg(args)
assert args.exp == "pilot_clean_text_scene224_b_anchor3d", f"Unexpected exp: {args.exp}"
denoiser = cfg.model.pipeline.model_cfg.denoiser
scene_enc = cfg.model.pipeline.scene_encoder
assert int(scene_enc.resize_short_side) == 224
assert bool(scene_enc.xyz_valid_downsample) is True
assert bool(scene_enc.xyz_anchor_enabled) is True
assert int(scene_enc.xyz_anchor_bands) == 6
assert bool(scene_enc.spatial_2d_pe_enabled) is True
assert bool(denoiser.mask_null_coord_token) is True
assert bool(denoiser.allow_empty_context_mask) is True
assert bool(denoiser.text_ca_use_rope) is False
assert bool(denoiser.scene_ca_use_rope) is False
assert bool(denoiser.context_ca_use_rope) is False
assert bool(cfg.model.model_cfg.condition_mask.generation_cfg_states.enabled) is True
assert bool(cfg.model.pipeline.args.cfg_strict_text_uncond) is True
assert bool(cfg.model.pipeline.args.cfg_consistent_uncond_features) is True
assert float(cfg.model.model_cfg.mano0_dropout_prob) == 0.5
sources = resolve_train_sources(cfg)
build_recovery_checkpoint(Path("/tmp/ghm_v2_preflight_scene224_b"), cfg.logging)
print(
    f"[preflight] exp={args.exp} scene_short_side={scene_enc.resize_short_side} "
    f"xyz_valid_downsample={scene_enc.xyz_valid_downsample} xyz_anchor={scene_enc.xyz_anchor_enabled} "
    f"sources={len(sources)} global_batch={cfg.train.batch_size * cfg.train.accumulate_grad_batches * cfg.runtime.devices} "
    f"max_steps={cfg.train.max_steps} warm_start={bool(args.weights_only_ckpt_path)}",
    flush=True,
)
PY

"$PYTHON_BIN" -m unittest tests.denoiser.text_injection_bugfix_unittest tests.scene.scene_anchor3d_unittest

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] configuration and unit tests passed; training not started"
  printf '%q ' "$PYTHON_BIN" -m torch.distributed.run \
    --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    script/train_minimal.py "${TRAIN_ARGS[@]}"
  printf '\n'
  exit 0
fi

DONE_MARKER="${MIRROR_DIR}/training_completed.done"
LOCK_DIR="${MIRROR_DIR}/race_owner.lockdir"
if [[ -f "$DONE_MARKER" ]]; then
  echo "[race] ${RUN_NAME} already completed ($(cat "$DONE_MARKER")); exiting 0 to release GPUs."
  exit 0
fi

acquire_race_lock() {
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    return 0
  fi
  if [[ -f "${LOCK_DIR}/heartbeat" ]]; then
    local now_ts hb_ts
    now_ts="$(date +%s)"
    hb_ts="$(stat -c %Y "${LOCK_DIR}/heartbeat" 2>/dev/null || echo "$now_ts")"
    if (( now_ts - hb_ts > 300 )); then
      echo "[race] reclaiming stale lock (${LOCK_DIR}, age=$((now_ts - hb_ts))s)"
      rm -rf "$LOCK_DIR"
      mkdir "$LOCK_DIR" 2>/dev/null && return 0
    fi
  fi
  return 1
}

if ! acquire_race_lock; then
  OWNER_INFO="$(cat "${LOCK_DIR}/owner.txt" 2>/dev/null || echo 'unknown')"
  echo "[race] another queue replica already owns ${RUN_NAME} (${OWNER_INFO}); exiting 0 to release GPUs."
  exit 0
fi

printf 'host=%s pid=%s started=%s\n' "$(hostname)" "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${LOCK_DIR}/owner.txt"
touch "${LOCK_DIR}/heartbeat"
(
  while [[ -d "$LOCK_DIR" ]]; do
    touch "${LOCK_DIR}/heartbeat" 2>/dev/null || true
    sleep 30
  done
) &
HEARTBEAT_PID=$!
cleanup_race_lock() {
  kill "$HEARTBEAT_PID" 2>/dev/null || true
  rm -rf "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_race_lock EXIT

echo "[launch] OUTPUT_ROOT=${OUTPUT_ROOT} MIRROR_DIR=${MIRROR_DIR} RUN_NAME=${RUN_NAME} HOST=$(hostname)" | tee -a "${MIRROR_DIR}/worker_launch.txt"

"$PYTHON_BIN" -m torch.distributed.run \
  --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  script/train_minimal.py "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${MIRROR_DIR}/console.log"

date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE_MARKER"

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$RUN_NAME" "$MIRROR_DIR" <<'PY' || echo "[mirror] warning: post-run mirror encountered non-fatal error"
import shutil
import sys
from pathlib import Path
import torch

output_root, run_name, mirror_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
mirror_dir.mkdir(parents=True, exist_ok=True)
runs_dir = output_root / "runs"
candidates = sorted([p for p in runs_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime) if runs_dir.exists() else []
if not candidates:
    print(f"[mirror] no run directory found under {runs_dir} for {run_name}", flush=True)
    raise SystemExit(0)

latest_run = candidates[-1]
(mirror_dir / "source_run_dir.txt").write_text(str(latest_run) + "\n", encoding="utf-8")
for small_file in latest_run.rglob("*"):
    if small_file.is_file() and small_file.suffix in {".yaml", ".json", ".csv", ".txt"} and small_file.stat().st_size <= 20 * 1024 * 1024:
        rel = small_file.relative_to(latest_run)
        dst = mirror_dir / "logs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(small_file, dst)

ckpts = sorted(latest_run.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
if ckpts:
    final_ckpt = ckpts[-1]
    free_bytes = shutil.disk_usage(mirror_dir).free
    if free_bytes >= 15 * (1024 ** 3):
        raw = torch.load(final_ckpt, map_location="cpu", weights_only=False)
        slim = {
            "state_dict": raw["state_dict"],
            "global_step": raw.get("global_step"),
            "epoch": raw.get("epoch"),
            "hyper_parameters": raw.get("hyper_parameters"),
            "source_checkpoint": str(final_ckpt),
        }
        out_ckpt = mirror_dir / f"{final_ckpt.stem}_weights_only.ckpt"
        torch.save(slim, out_ckpt)
        print(f"[mirror] saved slim weights-only checkpoint to {out_ckpt}", flush=True)
    else:
        print(f"[mirror] skipped slim checkpoint copy (free_gb={free_bytes / (1024**3):.1f})", flush=True)
PY
