#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
EXP_NAME="${EXP_NAME:-full_big_text_bugfix_lowlr30k}"
TRAIN_SEED="${TRAIN_SEED:-42}"
RUN_NAME="${RUN_NAME:-${EXP_NAME}_seed${TRAIN_SEED}}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ACCUM_STEPS="${ACCUM_STEPS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-410000}"
MASTER_PORT="${MASTER_PORT:-29619}"

DRY_RUN="${DRY_RUN:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    --smoke)
      SMOKE_TEST=1
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

DEFAULT_INIT_CKPT="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/${RUN_NAME}/initialization/step00380000_lowlr1e5_init.ckpt"

if [[ -z "${OUTPUT_ROOT:-}" ]]; then
  GLOBAL_FREE_KB="$(df -Pk /inspire/hdd/global_user/ky26130 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
  if [[ "${GLOBAL_FREE_KB:-0}" -ge 52428800 ]]; then
    OUTPUT_ROOT="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/${RUN_NAME}"
  else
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
      fs_type="$(df -PT "$candidate_dir" 2>/dev/null | awk 'NR==2 {print $2}' || echo overlay)"
      if [[ -d "$candidate_dir" && -w "$candidate_dir" && "$fs_type" != "overlay" && "$fs_type" != "tmpfs" ]]; then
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
fi
mkdir -p "$OUTPUT_ROOT"

MIRROR_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/${RUN_NAME}"
mkdir -p "$MIRROR_DIR"

# Auto-resume from latest recovery checkpoint if this job was preempted/restarted;
# otherwise start from the migrated 380k low-LR (1e-5) initialization checkpoint.
if [[ -z "${CKPT_PATH:-}" && "${DRY_RUN}" != "1" && -d "${OUTPUT_ROOT}/runs" ]]; then
  LATEST_RECOVERY_CKPT="$(find "${OUTPUT_ROOT}/runs" -path '*/checkpoints/recovery/step*.ckpt' -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
  if [[ -n "${LATEST_RECOVERY_CKPT}" && -f "${LATEST_RECOVERY_CKPT}" ]]; then
    echo "[auto-resume] found recovery checkpoint: ${LATEST_RECOVERY_CKPT}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
    CKPT_PATH="${LATEST_RECOVERY_CKPT}"
  fi
fi
CKPT_PATH="${CKPT_PATH:-$DEFAULT_INIT_CKPT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-/tmp/ghm_v2_lowlr_${MASTER_PORT}}"
mkdir -p "$TMPDIR"

export HOLOASSIST_NO_LATENTACT_TEST_ROOT="${HOLOASSIST_NO_LATENTACT_TEST_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915}"
export GENHAND_DATASET_INDEX_CACHE_DIR="${GENHAND_DATASET_INDEX_CACHE_DIR:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

TRAIN_ARGS=(
  --exp "$EXP_NAME"
  --run-name "$RUN_NAME"
  --note "${NOTE:-low-LR 1e-5 continuation from full_big_text_bugfix step00380000 (380k->410k, AdamW state preserved, egodex all_21); seed=$TRAIN_SEED}"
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
  --ckpt-path "$CKPT_PATH"
  --save-final-checkpoint
  "${EXTRA_ARGS[@]}"
)

if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--max-epochs 1 --limit-train-batches 2 --limit-val-batches 0 --logger none)
fi

"$PYTHON_BIN" - "${TRAIN_ARGS[@]}" <<'PY'
from pathlib import Path
from script.train_minimal import build_cfg, parse_args, resolve_train_sources
from model.utils.recovery_checkpoint import build_recovery_checkpoint

args = parse_args()
cfg = build_cfg(args)
denoiser = cfg.model.pipeline.model_cfg.denoiser
assert args.exp == "full_big_text_bugfix_lowlr30k", f"unexpected exp: {args.exp}"
assert bool(denoiser.mask_null_coord_token) is True
assert bool(denoiser.allow_empty_context_mask) is True
assert bool(denoiser.text_ca_use_rope) is False
assert bool(denoiser.scene_ca_use_rope) is False
assert bool(denoiser.context_ca_use_rope) is False
assert bool(cfg.model.model_cfg.condition_mask.generation_cfg_states.enabled) is True
assert bool(cfg.model.pipeline.args.cfg_strict_text_uncond) is True
assert bool(cfg.model.pipeline.args.cfg_consistent_uncond_features) is True
assert float(cfg.model.model_cfg.mano0_dropout_prob) == 0.5
assert str(cfg.model.pipeline.args.egodex_cr_j3d_mode) == "all_21", (
    f"expected egodex_cr_j3d_mode=all_21, got {cfg.model.pipeline.args.egodex_cr_j3d_mode}"
)
assert abs(float(cfg.optimizer.lr) - 1e-5) < 1e-12, f"unexpected lr: {cfg.optimizer.lr}"
assert abs(float(cfg.scheduler.scheduler.eta_min) - 1e-5) < 1e-12
assert abs(float(cfg.scheduler.scheduler.warmup_start_lr) - 1e-5) < 1e-12
assert int(cfg.scheduler.scheduler.T_max) == 200000
assert int(cfg.scheduler.scheduler.warmup_steps) == 4000
global_batch = cfg.train.batch_size * cfg.train.accumulate_grad_batches * cfg.runtime.devices
assert global_batch == 128, f"expected global_batch=128, got {global_batch}"
assert args.ckpt_path is not None and Path(args.ckpt_path).is_file(), f"missing ckpt: {args.ckpt_path}"
sources = resolve_train_sources(cfg)
build_recovery_checkpoint(Path("/tmp/ghm_v2_lowlr_preflight_ckpt"), cfg.logging)
print(
    f"[preflight] exp={args.exp} sources={len(sources)} "
    f"global_batch={global_batch} (devices={cfg.runtime.devices}, bs={cfg.train.batch_size}, accum={cfg.train.accumulate_grad_batches}) "
    f"lr={cfg.optimizer.lr} max_steps={cfg.train.max_steps} egodex_cr_j3d_mode={cfg.model.pipeline.args.egodex_cr_j3d_mode} "
    f"ckpt={args.ckpt_path}",
    flush=True,
)
PY

"$PYTHON_BIN" -m unittest tests.denoiser.text_injection_bugfix_unittest

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] configuration and bugfix unit tests passed; training not started"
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
    "$PYTHON_BIN" - "$OUTPUT_ROOT" "$MIRROR_DIR" <<'MS_PY' 2>/dev/null || true
import os, sys, time
from pathlib import Path
import torch

out_root, mirror_dir = Path(sys.argv[1]), Path(sys.argv[2])
ms_dir = mirror_dir / "milestones"
targets = {
    "step00385000.ckpt",
    "step00390000.ckpt",
    "step00395000.ckpt",
    "step00400000.ckpt",
    "step00405000.ckpt",
    "step00410000.ckpt",
}
if (out_root / "runs").exists():
    now_t = time.time()
    for p in (out_root / "runs").rglob("step*.ckpt"):
        if p.name in targets and (now_t - p.stat().st_mtime) >= 10.0 and p.stat().st_size >= int(2.5 * (1024 ** 3)):
            dst = ms_dir / f"{p.stem}_weights_only.ckpt"
            if not dst.exists():
                ms_dir.mkdir(parents=True, exist_ok=True)
                tmp_dst = ms_dir / f".{p.stem}_weights_only.ckpt.tmp"
                raw = torch.load(p, map_location="cpu", weights_only=False)
                torch.save({
                    "state_dict": raw["state_dict"],
                    "global_step": raw.get("global_step"),
                    "epoch": raw.get("epoch"),
                    "hyper_parameters": raw.get("hyper_parameters"),
                    "genhand_meta": raw.get("genhand_meta"),
                    "source_checkpoint": str(p),
                }, tmp_dst)
                os.replace(tmp_dst, dst)
MS_PY
    sleep 30
  done
) &
HEARTBEAT_PID=$!
cleanup_race_lock() {
  kill "$HEARTBEAT_PID" 2>/dev/null || true
  rm -rf "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_race_lock EXIT

echo "[launch] OUTPUT_ROOT=${OUTPUT_ROOT} MIRROR_DIR=${MIRROR_DIR} RUN_NAME=${RUN_NAME} HOST=$(hostname) GPUS=${NUM_GPUS}" | tee -a "${MIRROR_DIR}/worker_launch.txt"

"$PYTHON_BIN" -m torch.distributed.run \
  --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  script/train_minimal.py "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${MIRROR_DIR}/console.log"

date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE_MARKER"

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$RUN_NAME" "$MIRROR_DIR" <<'PY' || echo "[mirror] warning: post-run mirror encountered non-fatal error"
import os
import shutil
import sys
from pathlib import Path
import torch

output_root, run_name, mirror_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
mirror_dir.mkdir(parents=True, exist_ok=True)
runs_dir = output_root / "runs"
candidates = sorted([p for p in runs_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime) if runs_dir.exists() else []
with_ckpts = [p for p in candidates if any(p.rglob("*.ckpt"))]
if with_ckpts:
    candidates = with_ckpts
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
            "genhand_meta": raw.get("genhand_meta"),
            "source_checkpoint": str(final_ckpt),
        }
        out_ckpt = mirror_dir / f"{final_ckpt.stem}_weights_only.ckpt"
        tmp_ckpt = mirror_dir / f".{final_ckpt.stem}_weights_only.ckpt.tmp"
        torch.save(slim, tmp_ckpt)
        os.replace(tmp_ckpt, out_ckpt)
        print(f"[mirror] saved slim weights-only checkpoint to {out_ckpt}", flush=True)
    else:
        print(f"[mirror] skipped slim checkpoint copy (free_gb={free_bytes / (1024**3):.1f})", flush=True)
PY
