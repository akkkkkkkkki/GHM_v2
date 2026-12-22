#!/usr/bin/env bash
set -euo pipefail

# SOP Stage-1 Fast Canary Training Launcher
# Supports:
#   --arm a         : Pure Text Only (sop_canary_a_puretext_v3, 12k steps)
#   --arm b         : 3-State Interleaved <TGT> Visual+3D Prompt + Text (sop_canary_b_visprompt_3state_v3, 12k steps)
#   --arm c         : Dual-Mode Regression+Diffusion Retention (sop_canary_c_dualmode_retention_v3, 20k steps)
#   --arm d         : Pure In-Sentence Multi-Object Interleaved <TGT> (no decoupled side-channel CA, 20k steps)
#   --bundle DIR    : Optional custom text bundle compiled by `script/sop_build_custom_text_sidecar.py compile-jsonl`
#                     (auto-generates a derived YAML in conf/experiment/ wiring the bundle's sidecars & H5 overlays!)
#   --dry-run       : Run preflight config & dataset resolution check without starting GPU training
#   --smoke         : Run 2-batch smoke check

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
ARM="b"
BUNDLE_DIR=""
BUNDLE_ONLY="0"
FROM_V3A="0"
TRAIN_SEED="${TRAIN_SEED:-42}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ACCUM_STEPS="${ACCUM_STEPS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-}"
MASTER_PORT="${MASTER_PORT:-29661}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm)
      ARM="${2:?missing arm a|b|c}"
      shift 2
      ;;
    --arm=*)
      ARM="${1#*=}"
      shift
      ;;
    --bundle)
      BUNDLE_DIR="${2:?missing bundle dir}"
      shift 2
      ;;
    --bundle=*)
      BUNDLE_DIR="${1#*=}"
      shift
      ;;
    --bundle-only)
      BUNDLE_ONLY="1"
      shift
      ;;
    --from-v3a)
      FROM_V3A="1"
      shift
      ;;
    --num-gpus)
      NUM_GPUS="${2:?missing num gpus}"
      shift 2
      ;;
    --max-steps)
      MAX_STEPS="${2:?missing max steps}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --smoke)
      SMOKE_TEST=1
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

case "$ARM" in
  a|A|puretext)
    BASE_EXP="sop_canary_a_puretext_v3"
    DEFAULT_STEPS=12000
    MASTER_PORT="${MASTER_PORT_A:-29661}"
    ;;
  b|B|visprompt)
    BASE_EXP="sop_canary_b_visprompt_3state_v3"
    DEFAULT_STEPS=12000
    MASTER_PORT="${MASTER_PORT_B:-29662}"
    ;;
  c|C|dualmode)
    BASE_EXP="sop_canary_c_dualmode_retention_v3"
    DEFAULT_STEPS=20000
    MASTER_PORT="${MASTER_PORT_C:-29663}"
    ;;
  d|D|intext|pure_intext)
    BASE_EXP="sop_canary_d_pure_intext_interleaved_v3"
    DEFAULT_STEPS=20000
    MASTER_PORT="${MASTER_PORT_D:-29664}"
    ;;
  *)
    echo "Unknown --arm=${ARM} (expected a, b, c, or d)" >&2
    exit 1
    ;;
esac

if [[ "$FROM_V3A" == "1" ]]; then
  V3A_MS_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3a_hi224_noln_scratch100k_seed42/milestones"
  LATEST_V3A_CKPT="$(ls -1 "${V3A_MS_DIR}"/step*_weights_only.ckpt 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "$LATEST_V3A_CKPT" ]]; then
    echo "ERROR: No Scene v3a milestone weights_only checkpoint found in ${V3A_MS_DIR}" >&2
    exit 1
  fi
  WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-$LATEST_V3A_CKPT}"
  LR="${LR:-2.5e-5}"
  DEFAULT_STEPS=5000
  echo "[from-v3a] Using Scene v3a 100k backbone: ${WEIGHTS_ONLY_CKPT_PATH} (lr=${LR}, default_steps=${DEFAULT_STEPS})"
fi

MAX_STEPS="${MAX_STEPS:-$DEFAULT_STEPS}"
if [[ "$NUM_GPUS" == "2" && "$BATCH_SIZE" == "16" && "$ACCUM_STEPS" == "1" ]]; then
  ACCUM_STEPS=4
elif [[ "$NUM_GPUS" == "4" && "$BATCH_SIZE" == "16" && "$ACCUM_STEPS" == "1" ]]; then
  ACCUM_STEPS=2
fi

EXP_NAME="${EXP_NAME:-$BASE_EXP}"
if [[ -n "$BUNDLE_DIR" ]]; then
  BUNDLE_DIR="$(realpath "$BUNDLE_DIR")"
  BUNDLE_TAG="$(basename "$BUNDLE_DIR" | tr -cs 'a-zA-Z0-9_' '_')"
  DERIVED_EXP="sop_derived_${BASE_EXP}_${BUNDLE_TAG}"
  DERIVED_YAML="${ROOT_DIR}/conf/experiment/${DERIVED_EXP}.yaml"
  "$PYTHON_BIN" - "$BASE_EXP" "$BUNDLE_DIR" "$DERIVED_YAML" "$ARM" "$BUNDLE_ONLY" <<'PY'
import json, sys
from pathlib import Path
import yaml

base_exp, bundle_dir, out_yaml, arm, bundle_only = (
    sys.argv[1],
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    sys.argv[4].lower(),
    sys.argv[5] == "1",
)
manifest_path = bundle_dir / "bundle_manifest.json"
if not manifest_path.is_file():
    raise FileNotFoundError(f"Missing bundle_manifest.json in {bundle_dir}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

source_name_map = {
    "hot3d": "text120_ego_hot3d_hamer_v4",
    "oakink2clip": "text120_ego_oakink2clip",
    "taco": "text120_ego_taco",
    "hoi4d": "text120_ego_hoi4d",
    "arctic": "text120_ego_arctic",
    "h2o": "text120_ego_h2o",
}

from script.train_minimal import build_cfg, parse_args
from omegaconf import OmegaConf
sys.argv = ["train_minimal.py", "--exp", base_exp, "--no-load-llm"]
base_cfg = build_cfg(parse_args())
ordered_base_sources = [OmegaConf.to_container(s, resolve=False) for s in base_cfg.data.train_sources]
base_sources = {str(s["name"]): s for s in ordered_base_sources}
template_src = dict(ordered_base_sources[0])

patched_by_name = {}
extra_sources = []
overlay_root = Path(manifest["h5_overlay_root"])
for ds_entry in manifest.get("datasets", []):
    ds = ds_entry["dataset"]
    sname = source_name_map.get(ds)
    if not sname:
        continue
    ov_dir = overlay_root / ds / ds_entry.get("split", "train")
    if ov_dir.is_dir() and any(ov_dir.glob("*.h5")):
        if sname in base_sources:
            patched = dict(base_sources[sname])
        else:
            patched = dict(template_src)
            patched.pop("config", None)
            patched.pop("dataset", None)
            patched["name"] = sname
            extra_sources.append(sname)
        patched["data_dir"] = str(ov_dir)
        patched.pop("sequence_length_manifest", None)
        patched.pop("train_sequence_length_manifest", None)
        if isinstance(patched.get("sliding_window"), dict):
            patched["sliding_window"] = {**patched["sliding_window"], "consistent_text": False}
        if arm in ("a", "puretext"):
            patched["text_stripped_prob"] = 1.0
        patched_by_name[sname] = patched

final_train_sources = []
if bundle_only and patched_by_name:
    for s in ordered_base_sources:
        sn = str(s["name"])
        if sn in patched_by_name:
            final_train_sources.append(patched_by_name[sn])
    for sn in extra_sources:
        final_train_sources.append(patched_by_name[sn])
else:
    for s in ordered_base_sources:
        sn = str(s["name"])
        final_train_sources.append(patched_by_name.get(sn, s))
    for sn in extra_sources:
        final_train_sources.append(patched_by_name[sn])

cfg_dict = {
    "_base_experiment": base_exp,
    "_open_dict_merge": True,
    "data": {
        "train_sources": final_train_sources,
    },
}
if arm not in ("a", "puretext"):
    cfg_dict["data"]["train_coordinate_sidecar_root"] = manifest["coord_sidecar_root"]
    cfg_dict["data"]["train_coordinate_text_sidecar_root"] = manifest["interleaved_sidecar_root"]
    cfg_dict["data"]["train_coordinate_text_mode"] = "interleaved_3state"

out_yaml.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
print(f"[bundle] Wrote derived experiment config -> {out_yaml}", flush=True)
PY
  EXP_NAME="$DERIVED_EXP"
fi

RUN_NAME="${RUN_NAME:-${EXP_NAME}_${MAX_STEPS}steps_seed${TRAIN_SEED}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/${RUN_NAME}}"
MIRROR_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/${RUN_NAME}"
mkdir -p "$OUTPUT_ROOT" "$MIRROR_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export GENHAND_DATASET_INDEX_CACHE_DIR="${GENHAND_DATASET_INDEX_CACHE_DIR:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices}"
export HOLOASSIST_NO_LATENTACT_TEST_ROOT="${HOLOASSIST_NO_LATENTACT_TEST_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

TRAIN_ARGS=(
  --exp "$EXP_NAME"
  --run-name "$RUN_NAME"
  --note "${NOTE:-SOP Stage-1 Canary (${EXP_NAME}); arm=${ARM}; steps=${MAX_STEPS}; seed=${TRAIN_SEED}}"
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

if [[ -z "${CKPT_PATH:-}" && "${DRY_RUN}" != "1" && -d "${OUTPUT_ROOT}/runs" ]]; then
  LATEST_RECOVERY_CKPT="$(find "${OUTPUT_ROOT}/runs" -path '*/checkpoints/recovery/step*.ckpt' -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
  if [[ -n "${LATEST_RECOVERY_CKPT}" && -f "${LATEST_RECOVERY_CKPT}" ]]; then
    echo "[auto-resume] found recovery checkpoint: ${LATEST_RECOVERY_CKPT}" | tee -a "${MIRROR_DIR}/worker_launch.txt"
    CKPT_PATH="${LATEST_RECOVERY_CKPT}"
    WEIGHTS_ONLY_CKPT_PATH=""
  fi
fi

if [[ -n "${CKPT_PATH:-}" ]]; then
  TRAIN_ARGS+=(--ckpt-path "$CKPT_PATH")
elif [[ -n "${WEIGHTS_ONLY_CKPT_PATH:-}" ]]; then
  TRAIN_ARGS+=(--weights-only-ckpt-path "$WEIGHTS_ONLY_CKPT_PATH")
fi
if [[ -n "${LR:-}" ]]; then
  TRAIN_ARGS+=(--lr "$LR")
fi
if [[ "$SMOKE_TEST" == "1" ]]; then
  TRAIN_ARGS+=(--max-epochs 1 --limit-train-batches 2 --limit-val-batches 0 --logger none)
fi

"$PYTHON_BIN" - "${TRAIN_ARGS[@]}" <<'PY'
from script.train_minimal import build_cfg, parse_args, resolve_train_sources
from model.utils.recovery_checkpoint import build_recovery_checkpoint
from pathlib import Path
import tempfile
args = parse_args()
cfg = build_cfg(args)
with tempfile.TemporaryDirectory() as _td:
    build_recovery_checkpoint(Path(_td), cfg.logging)
denoiser = cfg.model.pipeline.model_cfg.denoiser
se = cfg.model.pipeline.scene_encoder
sources = resolve_train_sources(cfg)
print(
    f"[sop-canary preflight] exp={args.exp} | train_modes={list(cfg.model.model_cfg.train_modes)} | "
    f"interleaved_target_mode={denoiser.interleaved_target_mode} "
    f"decoupled_ca={denoiser.get('interleaved_target_decoupled_ca', True)} "
    f"splice_mode={denoiser.get('interleaved_splice_mode', 'gated_add')} "
    f"splice_gate={denoiser.get('interleaved_init_splice_gate', 0.1)} "
    f"res_gates={denoiser.get('sinkfree_use_residual_gates', True)} | "
    f"coord_text_mode={cfg.data.train_coordinate_text_mode} | "
    f"scene_res={se.resize_short_side} xyz_ln={se.get('use_xyz_layernorm', True)} | "
    f"sources={len(sources)} ({[s.name for s in sources]}) | "
    f"global_batch={cfg.train.batch_size * cfg.train.accumulate_grad_batches * cfg.runtime.devices} | "
    f"max_steps={cfg.train.max_steps}",
    flush=True,
)
PY

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] SOP Canary configuration verified; training not started."
  printf '%q ' "$PYTHON_BIN" -m torch.distributed.run \
    --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    script/train_minimal.py "${TRAIN_ARGS[@]}"
  printf '\n'
  exit 0
fi

# Atomic multi-pool race-winner guard: allows queuing race replicas across pools/specs without collision
RACE_TOKEN="$(hostname)-$$-$(date +%s)"
export MIRROR_DIR RACE_TOKEN
set +e
"$PYTHON_BIN" - <<'PY'
import fcntl, json, os, socket, sys, time
from pathlib import Path

mdir = Path(os.environ["MIRROR_DIR"])
token = os.environ["RACE_TOKEN"]
if (mdir / "training_completed.done").is_file() and (mdir / "final_weights_only.ckpt").is_file():
    print(f"[race-guard] {mdir.name} already completed; exiting 0 cleanly.", flush=True)
    sys.exit(42)

lock_path = mdir / ".race_claim.flock"
hb_path = mdir / "race_winner_heartbeat.json"
clog_path = mdir / "console.log"
with lock_path.open("a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    now = time.time()
    if clog_path.is_file():
        clog_age = now - float(clog_path.stat().st_mtime)
        if clog_age < 180.0:
            print(f"[race-guard] Live console.log updating for {mdir.name} (age={clog_age:.1f}s); exiting 0!", flush=True)
            sys.exit(42)
    if hb_path.is_file():
        try:
            cur = json.loads(hb_path.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
        age = now - float(cur.get("updated_ts", 0.0))
        if cur.get("token") and cur.get("token") != token and age < 180.0:
            print(f"[race-guard] Another replica is actively training {mdir.name} (host={cur.get('host')}); exiting 0!", flush=True)
            sys.exit(42)
    payload = {"token": token, "host": socket.gethostname(), "pid": os.getpid(), "started_ts": now, "updated_ts": now}
    tmp = hb_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(hb_path)
    print(f"[race-guard] Claimed active winner lock for {mdir.name} (token={token})", flush=True)
PY
CLAIM_RC=$?
set -e
if [[ "$CLAIM_RC" == "42" ]]; then
  exit 0
elif [[ "$CLAIM_RC" != "0" ]]; then
  exit "$CLAIM_RC"
fi

(
  while true; do
    sleep 30
    "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1 || true
import fcntl, json, os, time
from pathlib import Path
mdir = Path(os.environ["MIRROR_DIR"])
token = os.environ["RACE_TOKEN"]
hb_path = mdir / "race_winner_heartbeat.json"
with (mdir / ".race_claim.flock").open("a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    if hb_path.is_file():
        cur = json.loads(hb_path.read_text(encoding="utf-8"))
        if cur.get("token") == token:
            cur["updated_ts"] = time.time()
            tmp = hb_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
            tmp.replace(hb_path)
PY
  done
) &
HB_PID=$!

cleanup_race_lock() {
  kill "$HB_PID" >/dev/null 2>&1 || true
  "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1 || true
import fcntl, json, os
from pathlib import Path
mdir = Path(os.environ["MIRROR_DIR"])
token = os.environ["RACE_TOKEN"]
hb_path = mdir / "race_winner_heartbeat.json"
with (mdir / ".race_claim.flock").open("a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    if hb_path.is_file():
        cur = json.loads(hb_path.read_text(encoding="utf-8"))
        if cur.get("token") == token:
            hb_path.unlink(missing_ok=True)
PY
}
trap cleanup_race_lock EXIT INT TERM

echo "[launch] OUTPUT_ROOT=${OUTPUT_ROOT} MIRROR_DIR=${MIRROR_DIR} RUN_NAME=${RUN_NAME} HOST=$(hostname)" | tee -a "${MIRROR_DIR}/worker_launch.txt"

"$PYTHON_BIN" -m torch.distributed.run \
  --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  script/train_minimal.py "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${MIRROR_DIR}/console.log"

date -u +%Y-%m-%dT%H:%M:%SZ > "${MIRROR_DIR}/training_completed.done"

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$MIRROR_DIR" <<'PY' || echo "[mirror] warning: post-run slim export encountered non-fatal error"
import shutil, sys
from pathlib import Path
import torch

output_root, mirror_dir = Path(sys.argv[1]), Path(sys.argv[2])
runs_dir = output_root / "runs"
candidates = sorted([p for p in runs_dir.iterdir() if p.is_dir() and any(p.rglob("*.ckpt"))], key=lambda p: p.stat().st_mtime) if runs_dir.exists() else []
if candidates:
    latest_run = candidates[-1]
    (mirror_dir / "source_run_dir.txt").write_text(str(latest_run) + "\n", encoding="utf-8")
    ckpts = sorted(latest_run.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    if ckpts and shutil.disk_usage(mirror_dir).free >= 10 * (1024 ** 3):
        final_ckpt = ckpts[-1]
        raw = torch.load(final_ckpt, map_location="cpu", weights_only=False)
        out_ckpt = mirror_dir / "final_weights_only.ckpt"
        torch.save({
            "state_dict": raw["state_dict"],
            "global_step": raw.get("global_step"),
            "epoch": raw.get("epoch"),
            "hyper_parameters": raw.get("hyper_parameters"),
            "genhand_meta": raw.get("genhand_meta"),
            "source_checkpoint": str(final_ckpt),
        }, out_ckpt)
        print(f"[mirror] saved slim weights-only checkpoint -> {out_ckpt}", flush=True)
PY
