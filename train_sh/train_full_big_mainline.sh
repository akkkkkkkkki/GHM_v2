#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
EXP_NAME="0917_xperience_holoassist_full_big_no_latentact"
BASE_EXP_NAME="0913_xperience_holoassist_delta_go_joint_infill"
TRAIN_SEED="${TRAIN_SEED:-42}"
RUN_NAME="${RUN_NAME:-${EXP_NAME}_seed${TRAIN_SEED}}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MASTER_PORT="${MASTER_PORT:-29597}"

COORD_ROOT="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1"
TEXT_ROOT="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1"
COORD_BASELINE="/inspire/hdd/global_user/ky26130/outputs/runs/0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/resolved_config.yaml"

export HOLOASSIST_NO_LATENTACT_TEST_ROOT="${HOLOASSIST_NO_LATENTACT_TEST_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915}"
export HOLOASSIST_ANNOTATION="${HOLOASSIST_ANNOTATION:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/source_metadata/holoassist/data-annotation-trainval-v1_1.json}"
export GENHAND_DATASET_INDEX_CACHE_DIR="${GENHAND_DATASET_INDEX_CACHE_DIR:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

if [[ -n "${CKPT_PATH:-}" || -n "${WEIGHTS_ONLY_CKPT_PATH:-}" ]]; then
  echo "[error] this is a scratch recipe; unset CKPT_PATH and WEIGHTS_ONLY_CKPT_PATH" >&2
  exit 2
fi
if [[ "$NUM_GPUS" != "8" || "$BATCH_SIZE" != "16" ]]; then
  echo "[error] this recipe is fixed at 8 GPUs x batch 16 x accumulation 1 (global batch 128)" >&2
  exit 2
fi

TRAIN_ARGS=(
  --exp "$EXP_NAME" --run-name "$RUN_NAME"
  --note "${NOTE:-full big: 0913 joint-infill + C0->CI consistency; aligned coordinate text/T5; generation regression+diffusion; MLP8; 4k warmup then 5e-5 floor; HoloAssist actions overlapping LatentAct tasks/test removed; no kp2d/camera noise/depth; scratch; seed=$TRAIN_SEED}"
  --seed "$TRAIN_SEED" --no-load-llm
  --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS"
  --bucket-size "${BUCKET_SIZE:-0}" --devices "$NUM_GPUS" --batching-mode sequence
)
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--max-epochs 1 --limit-train-batches 2 --limit-val-batches 0 --logger none)
fi

# DRY_RUN is config-only.  A normal run (or PREFLIGHT_ONLY) creates/validates
# the immutable no-LatentAct view once; it never alters the original data.
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  "$PYTHON_BIN" -m script.prepare_holoassist_no_latentact_test \
    --output-view "$HOLOASSIST_NO_LATENTACT_TEST_ROOT" \
    --annotation "$HOLOASSIST_ANNOTATION" --materialize --check-loader
fi

"$PYTHON_BIN" - "$COORD_ROOT" "$TEXT_ROOT" "$COORD_BASELINE" "$HOLOASSIST_NO_LATENTACT_TEST_ROOT" "${TRAIN_ARGS[@]}" <<'PY'
import json
import sys
from pathlib import Path

from script.train_minimal import build_cfg, parse_args, resolve_train_sources, resolve_val_sources

coord_root = Path(sys.argv.pop(1)).resolve()
text_root = Path(sys.argv.pop(1)).resolve()
coord_baseline = Path(sys.argv.pop(1)).resolve()
view = Path(sys.argv.pop(1)).resolve()
args = parse_args()
cfg = build_cfg(args)
pipeline = cfg.model.pipeline
model_cfg = cfg.model.model_cfg

assert args.exp == "0917_xperience_holoassist_full_big_no_latentact"
assert args.ckpt_path is None and args.weights_only_ckpt_path is None
assert list(model_cfg.train_modes) == ["regression", "diffusion"]
assert not bool(model_cfg.generation_sources_diffusion_only)
assert pipeline.endecoder.encode_type == "cam0_prev_go_abs_transl"
assert list(pipeline.args.go_c0_rollout_modes) == ["regression", "diffusion"]
assert pipeline.args.weights.global_orient_c0_rollout_chordal > 0
assert pipeline.args.weights.global_orient_c0_chordal == 0
assert pipeline.args.weights.go_c0_to_ci_consistency > 0
assert pipeline.args.weights.transl_c0_to_ci_consistency > 0
assert not pipeline.args.transl_c0_diffusion_timestep_weight.enabled
assert model_cfg.disable_wrist_in_reconstruction and model_cfg.disable_mano0_in_reconstruction
for mode in ("regression", "diffusion"):
    span = model_cfg.condition_mask.f_imgseq_span_mask[mode]
    assert span.mask_cliffcam and span.mask_wrist
    assert span.drop_prob == 0.75 and span.max_drop_nframes == 60

assert str(cfg.data.train_coordinate_text_mode) == "aligned_coord_text"
assert str(cfg.data.val_coordinate_text_mode) == "off"
assert Path(cfg.data.train_coordinate_sidecar_root).resolve() == coord_root
assert Path(cfg.data.train_coordinate_text_sidecar_root).resolve() == text_root
assert cfg.data.val_coordinate_sidecar_root is None
assert cfg.data.val_coordinate_text_sidecar_root is None
assert str(pipeline.model_cfg.denoiser.coord_token_mode) == "append_text"
assert float(pipeline.model_cfg.denoiser.mlp_ratio) == 8.0
assert cfg.train.batch_size == 16 and cfg.train.accumulate_grad_batches == 1
assert cfg.runtime.devices == 8
assert cfg.scheduler.scheduler._target_ == "model.utils.lr_scheduler.LinearWarmupClampedCosineAnnealingLR"
assert cfg.scheduler.scheduler.T_max == 200000
assert float(cfg.scheduler.scheduler.eta_min) == 0.00005

sources = resolve_train_sources(cfg)
names = [source.name for source in sources]
assert len(sources) == 16, names
assert "text120_ego_holoassist" not in names
holo = next(source for source in sources if source.name == "text120_ego_holoassist_no_latentact_tasks_test")
assert holo.data_dir.resolve() == view / "holoassist/train"
assert holo.sequence_length_manifest.resolve() == view / "manifests/train.jsonl"
generation = [source for source in sources if not source.force_no_text]
reconstruction = [source for source in sources if source.force_no_text]
assert len(generation) == 8 and len(reconstruction) == 8
for source in generation:
    assert source.coordinate_sidecar_root.resolve() == coord_root
    assert source.coordinate_text_mode == "aligned_coord_text"
    assert source.coordinate_text_sidecar_root.resolve() == text_root
for source in reconstruction:
    assert source.coordinate_sidecar_root is None
    assert source.coordinate_text_mode == "off"
    assert source.coordinate_text_sidecar_root is None
assert len(resolve_val_sources(cfg)) == 2

geometry = json.loads((coord_root / "manifest.json").read_text())
text = json.loads((text_root / "manifest.json").read_text())
assert geometry["schema"] == "genhand-sliding-coordinate-sidecar-v1"
assert text["schema"] == "genhand-sliding-coordinate-text-sidecar-v1"
assert geometry["complete"] and text["complete"]
assert Path(geometry["baseline_config"]).resolve() == coord_baseline
assert Path(text["baseline_config"]).resolve() == coord_baseline
assert geometry["baseline_config_sha256"] == text["baseline_config_sha256"]
assert Path(text["geometry_root"]).resolve() == coord_root

if view.is_dir():
    selection = json.loads((view / "selection.json").read_text())
    assert selection["schema"] == "holoassist-no-latentact-tasks-test-view-v1"
    counts = selection["counts"]
    assert counts["source"] == 17744
    assert counts["rejected"] == 274
    assert counts["accepted"] == 17470

print(
    f"[config] {args.exp}; joint-infill + C0->CI; all sources regression+diffusion; "
    f"MLP8; warmup/5e-5 floor; aligned coord text; HoloAssist no-LatentAct; "
    f"8x16xacc1 global batch 128; scratch",
    flush=True,
)
PY

"$PYTHON_BIN" -m unittest \
  script.joint_infill_training_unittest \
  script.reconstruction_input_policy_unittest \
  script.sliding_coords_unittest \
  script.generation_diffusion_only_unittest

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] configuration and CPU tests passed; data preflight/training not started"
  printf '%q ' "$PYTHON_BIN" -m torch.distributed.run \
    --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    script/train_minimal.py "${TRAIN_ARGS[@]}"
  printf '\n'
  exit 0
fi

# Validate both aligned sidecars against the loader.  The new HoloAssist view was checked above.
"$PYTHON_BIN" -m script.check_sliding_coords \
  --baseline-config "$COORD_BASELINE" \
  --root "$COORD_ROOT" --text-root "$TEXT_ROOT" \
  --samples-per-dataset "${SIDECAR_PREFLIGHT_SAMPLES:-24}"

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "[preflight] experiment=$EXP_NAME passed; training was not started"
  exit 0
fi

echo "[train] exp=$EXP_NAME; joint-infill + consistency + coordinate text + MLP8 + warmup; all sources regression+diffusion; no-LatentAct view; scratch"
exec "$PYTHON_BIN" -m torch.distributed.run \
  --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  script/train_minimal.py "${TRAIN_ARGS[@]}"
