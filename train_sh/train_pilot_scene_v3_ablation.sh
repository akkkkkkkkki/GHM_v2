#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"

VARIANT="v1"
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      VARIANT="${2:?missing variant v1|v2}"
      shift 2
      ;;
    --variant=*)
      VARIANT="${1#*=}"
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

case "$VARIANT" in
  1|v1|V1|a|A)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3a_hi224_noln}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3a_hi224_noln_scratch100k_seed42}"
    export MASTER_PORT="${MASTER_PORT:-29651}"
    ;;
  2|v2|V2|b|B)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3b_hi224_noln_heatmap_dyn}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3b_hi224_noln_heatmap_dyn_scratch100k_seed42}"
    export MASTER_PORT="${MASTER_PORT:-29652}"
    ;;
  3|v3|V3|c|C|v3c|V3C)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3c_hi224_noln_future_heatmap}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42}"
    export MASTER_PORT="${MASTER_PORT:-29653}"
    ;;
  4|v4|V4|d|D|v3d|V3D)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3d_hi224_noln_future_heatmap_ungated}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3d_hi224_noln_future_heatmap_ungated_scratch100k_seed42}"
    export MASTER_PORT="${MASTER_PORT:-29654}"
    ;;
  5|v5|V5|e|E|v3e|V3E)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d_scratch100k_seed42}"
    export MASTER_PORT="${MASTER_PORT:-29655}"
    ;;
  6|v6|V6|cf|CF|v3c_cf)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3c_cf_contrast_warm100k}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3c_cf_contrast_warm100k_30k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42/milestones/step00100000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-30000}"
    export MASTER_PORT="${MASTER_PORT:-29656}"
    ;;
  7|v7|full14|FULL14|v3c_full14)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3c_full14_xperience_noegodex}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3c_full14_xperience_noegodex_warm100k_100k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42/milestones/step00100000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-100000}"
    export MASTER_PORT="${MASTER_PORT:-29657}"
    ;;
  8|v8|f|F|v3f|V3F)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3f_full14_xper02_asym_ungate_drop20}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3f_full14_xper02_asym_ungate_drop20_warm100k_50k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3c_full14_xperience_noegodex_warm100k_100k_seed42/milestones/step00100000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-50000}"
    export MASTER_PORT="${MASTER_PORT:-29658}"
    ;;
  9|v9|g|G|v3g|V3G)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3g_verb_kinematics}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3g_verb_kinematics_xperv6_warmv3f50k_50k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3f_full14_xper02_asym_ungate_drop20_warm100k_50k_seed42/milestones/step00050000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-50000}"
    export MASTER_PORT="${MASTER_PORT:-29659}"
    ;;
  10|v10|h|H|v3h|V3H)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3h_token_anchor_all_relabel}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3h_token_anchor_all_relabel_warmv3g50k_50k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3g_verb_kinematics_xperv6_warmv3f50k_50k_seed42/milestones/step00050000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-50000}"
    export MASTER_PORT="${MASTER_PORT:-29660}"
    ;;
  11|v11|v3h_full|V3H_FULL|h_full|H_FULL)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3h_full400k_scratch}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3h_full400k_scratch_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-}"
    export LR="${LR:-1e-4}"
    export MAX_STEPS="${MAX_STEPS:-400000}"
    export MASTER_PORT="${MASTER_PORT:-29661}"
    ;;
  12|v12|i|I|v3i|V3I)
    export EXP_NAME="${EXP_NAME:-pilot_scene_v3i_heatmap_attn_bias}"
    export RUN_NAME="${RUN_NAME:-pilot_scene_v3i_heatmap_attn_bias_warmv3h150k_50k_seed42}"
    export WEIGHTS_ONLY_CKPT_PATH="${WEIGHTS_ONLY_CKPT_PATH:-/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3h_full400k_scratch_seed42/milestones/step00150000_weights_only.ckpt}"
    export LR="${LR:-5e-5}"
    export MAX_STEPS="${MAX_STEPS:-50000}"
    export MASTER_PORT="${MASTER_PORT:-29662}"
    ;;
  *)
    echo "Unknown --variant=${VARIANT} (expected v1..v5 or v3a..v3e)" >&2
    exit 1
    ;;
esac

export MAX_STEPS="${MAX_STEPS:-100000}"

IS_DRY_RUN=0
for arg in "${FORWARD_ARGS[@]}"; do
  if [[ "$arg" == "--dry-run" ]]; then
    IS_DRY_RUN=1
  fi
done

cd "$ROOT_DIR"
"$PYTHON_BIN" -m unittest tests.denoiser.scene_v3_unittest

if [[ "$IS_DRY_RUN" == "1" ]]; then
  exec bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a "${FORWARD_ARGS[@]}"
fi

# Atomic multi-pool race-winner guard: allows queuing replicas across dna_h100, emb_h200, and body_h100
# without two replicas ever colliding on the same RUN_NAME / OUTPUT_ROOT.
MIRROR_RUN_DIR="/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror/${RUN_NAME}"
mkdir -p "$MIRROR_RUN_DIR"
RACE_TOKEN="$(hostname)-$$-$(date +%s)"
export MIRROR_RUN_DIR RACE_TOKEN MAX_STEPS

set +e
"$PYTHON_BIN" - <<'PY'
import fcntl, json, os, socket, sys, time
from pathlib import Path

mdir = Path(os.environ["MIRROR_RUN_DIR"])
token = os.environ["RACE_TOKEN"]
max_steps = int(os.environ.get("MAX_STEPS", "100000"))
final_ckpt = mdir / "milestones" / f"step{max_steps:08d}_weights_only.ckpt"
if final_ckpt.is_file() and final_ckpt.stat().st_size > 1_000_000_000:
    print(f"[race-guard] {final_ckpt.name} already exists; exiting 0 cleanly.", flush=True)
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
            print(
                f"[race-guard] Live console.log is actively updating for {mdir.name} "
                f"(mtime_age={clog_age:.1f}s); exiting 0 to free GPUs!",
                flush=True,
            )
            sys.exit(42)
    if hb_path.is_file():
        try:
            cur = json.loads(hb_path.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
        age = now - float(cur.get("updated_ts", 0.0))
        if cur.get("token") and cur.get("token") != token and age < 180.0:
            print(
                f"[race-guard] Another replica is actively training {mdir.name} "
                f"(host={cur.get('host')}, heartbeat_age={age:.1f}s); exiting 0 to free GPUs!",
                flush=True,
            )
            sys.exit(42)
    payload = {
        "token": token,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started_ts": now,
        "updated_ts": now,
    }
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

# Background heartbeat loop (updates every 30s while this wrapper is alive)
(
  while true; do
    sleep 30
    "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1 || true
import fcntl, json, os, time
from pathlib import Path
mdir = Path(os.environ["MIRROR_RUN_DIR"])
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
mdir = Path(os.environ["MIRROR_RUN_DIR"])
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

bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a "${FORWARD_ARGS[@]}"
