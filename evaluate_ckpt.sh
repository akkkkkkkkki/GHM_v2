#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT_DIR/checkpoint_utils.sh"
PYTHON_BIN="${PYTHON:-python}"

OUT_ROOT="./eval_out"
PACKAGES_ROOT="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5"
HOT3D_ROOT="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d"
DEVICE="cuda"
CONFIG_NAME="config"
EXP=""
FPS="30"
RENDER_DEVICE="cuda"
CAMERA_MODE="dataset"
CKPT_PATH=""
H5_PATH=""
DATASET=""
SPLIT=""
SEQ=""
RUN_NAME=""
TASKS_CSV="${EVALUATE_TASKS:-reconstruction,generation,generation_wrist}"
RECONSTRUCTION_INFERENCE_MODE="${RECONSTRUCTION_INFERENCE_MODE:-regression}"
INFERENCE_SEED="${EVAL_INFERENCE_SEED:-1234}"
SKIP_RENDER="${EVAL_SKIP_RENDER:-0}"
RENDER_SCALE="${EVAL_RENDER_SCALE:-1.0}"
RENDER_SHOW_GT="${EVAL_RENDER_SHOW_GT:-auto}"
GUIDANCE_SCALE="${EVAL_GUIDANCE_SCALE:-}"
GENERATION_DIFFUSION_STEPS="${EVAL_GENERATION_DIFFUSION_STEPS:-}"
CFG_STRICT_TEXT_UNCOND="${EVAL_CFG_STRICT_TEXT_UNCOND:-}"
DRY_RUN=0
TEXT_LOCAL_FILES_ONLY=0
USE_FIRST_IMAGE_BACKGROUND=0
RECONSTRUCTION_PER_FRAME_BACKGROUND="${RECONSTRUCTION_PER_FRAME_BACKGROUND:-0}"
VISUAL_SIDECAR_ROOT="${VISUAL_SIDECAR_ROOT:-}"
RGB_ROOT="${RGB_ROOT:-}"
EXTRA_MODEL_ARGS=()

usage() {
    cat <<'EOF'
Usage:
  bash evaluate_ckpt.sh --ckpt-path PATH --h5-path PATH [options]
  bash evaluate_ckpt.sh --ckpt-path PATH --dataset NAME --split SPLIT --seq ID [options]

Required:
  --ckpt-path PATH              Checkpoint to evaluate.
  --h5-path PATH                Single sequence .h5 file. Alternatively use
                                --dataset, --split, and --seq together.
  --dataset NAME                Dataset directory name, for example hoi4d.
  --split train|val|test        Dataset split used with --dataset/--seq.
  --seq ID                      Sequence id, such as 86, seq_86, or seq_86.h5.

Task eval:
  --tasks LIST                  Comma/space separated task list.
                                Default: reconstruction,generation,generation_wrist
                                Valid tasks: reconstruction,generation,generation_wrist

Common options:
  --packages-root DIR           Default root for non-HOT3D datasets.
  --hot3d-root DIR             Default: /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d
  --out-root DIR                Default: ./eval_out
  --run-name NAME               Override checkpoint directory name under out-root.
  --device cuda|cpu             Inference device. Default: cuda
  --config-name NAME            Hydra config name. Default: config
  --exp NAME                    Experiment config override. If omitted,
                                demo/common.py infers resolved_config.yaml.
  --reconstruction-inference-mode regression|diffusion
                                How reconstruction inference runs. Default: regression.
  --visual-sidecar-root DIR     Atomically replace f_imgseq, bbox, and masks from
                                DIR/dataset/split/<join_key>.h5.
  --rgb-root DIR                Materialized frames for video overlays, laid out as
                                DIR/dataset/split/seq_N/000000.png.
  --render-scale VALUE          Scale video resolution and camera intrinsics together.
                                Default: 1.0.
  EVAL_RENDER_SHOW_GT=0|1       Force prediction-only or prediction+GT rendering.
                                Default: auto (existing task-specific behavior).
  EVAL_INFERENCE_SEED=N         Torch seed passed to script/demo.py. Default: 1234.
  EVAL_SKIP_RENDER=0|1          Keep prediction artifacts but skip rendering.
  EVAL_GUIDANCE_SCALE=VALUE     Temporarily override CFG guidance scale.
  EVAL_GENERATION_DIFFUSION_STEPS=N
                                Temporarily override generation DDIM steps.
  EVAL_CFG_STRICT_TEXT_UNCOND=0|1
                                Temporarily override strict text/coordinate
                                removal in the CFG unconditional branch.

Rendering:
  --fps VALUE                   Render FPS. Default: 30
  --render-device auto|cuda|cpu Camera render device. Default: cuda
  --camera-mode dataset|fixed   Camera render mode. Default: dataset
  --use-first-image-background  Reuse H5 first_img behind every rendered frame.
  --reconstruction-per-frame-background
                                Use matching RGB frames for reconstruction even when
                                --use-first-image-background is enabled for other tasks.
  --no-reconstruction-per-frame-background
                                Do not override --use-first-image-background.

Debug:
  --dry-run                     Print commands without running them.

Compatibility no-ops accepted by older wrappers:
  --full-eval
  --skip-demo
  --skip-render-incam
  --skip-generation-cliffcam
  --skip-sample-hybrid-overlay
  --skip-sensitivity
  --skip-sensitivity-render
  --bbx-condition
  --bbx-random-cases N
  --bbx-hands MODE
  --bbx-json PATH
  --mode MODE
  --sensitivity-mode MODE
  --render-world-raw-overlay
  --world-raw-translation-rollout-source SOURCE
  --demo-text TEXT
  --text TEXT
  --text-file PATH
  --sensitivity-max-frames N
  --world-max-frames N
  --include-default-texts
  --no-default-texts
  --no-include-sample-text
  --keep-intermediates

Local model assets passed through to demo:
  --scene-local-repo-path PATH
  --scene-local-checkpoint-path PATH
  --text-local-pretrained-path PATH
  --text-cache-dir PATH
  --text-local-files-only
EOF
}

require_value() {
    local option="$1"
    local value="${2:-}"
    if [[ -z "$value" ]]; then
        echo "Missing value for $option" >&2
        exit 2
    fi
}

sanitize_name() {
    local value="$1"
    value="${value%.*}"
    value="$(printf '%s' "$value" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/^_*//; s/_*$//')"
    if [[ -z "$value" ]]; then
        value="run"
    fi
    printf '%s' "$value"
}

resolve_h5_path() {
    local seq_file="$SEQ"

    if [[ -n "$H5_PATH" ]]; then
        return
    fi
    if [[ -z "$DATASET" || -z "$SPLIT" || -z "$SEQ" ]]; then
        echo "Pass --h5-path, or pass --dataset, --split, and --seq together." >&2
        usage >&2
        exit 2
    fi
    if [[ "$SPLIT" != "train" && "$SPLIT" != "val" && "$SPLIT" != "test" ]]; then
        echo "--split must be train, val, or test; got: $SPLIT" >&2
        exit 2
    fi

    seq_file="$(basename "$seq_file")"
    if [[ "$seq_file" != *.h5 ]]; then
        if [[ "$seq_file" != seq_* ]]; then
            seq_file="seq_${seq_file}"
        fi
        seq_file="${seq_file}.h5"
    fi
    if [[ "$DATASET" == "hot3d" ]]; then
        H5_PATH="$HOT3D_ROOT/$SPLIT/$seq_file"
    else
        H5_PATH="$PACKAGES_ROOT/$DATASET/$SPLIT/$seq_file"
    fi
}

infer_run_name_from_ckpt() {
    local path="$1"
    local rel
    local ckpt_dir

    if [[ "$path" == */runs/* ]]; then
        rel="${path#*/runs/}"
        printf '%s' "${rel%%/*}"
        return
    fi

    ckpt_dir="$(checkpoint_run_dir "$path")"
    printf '%s' "$(basename "$ckpt_dir")"
}

infer_ckpt_label_from_path() {
    checkpoint_label_from_path "$1"
}

infer_ckpt_dir_name() {
    local path="$1"
    local run_name
    local ckpt_label

    run_name="$(sanitize_name "$(infer_run_name_from_ckpt "$path")")"
    ckpt_label="$(sanitize_name "$(infer_ckpt_label_from_path "$path")")"
    printf '%s__%s' "$run_name" "$ckpt_label"
}

quote_cmd() {
    local quoted=()
    local arg
    for arg in "$@"; do
        quoted+=("$(printf '%q' "$arg")")
    done
    printf '%s ' "${quoted[@]}"
}

parse_tasks() {
    local raw="$1"
    local normalized
    local task
    SELECTED_TASKS=()
    normalized="${raw//,/ }"
    for task in $normalized; do
        case "$task" in
            reconstruction|generation|generation_wrist)
                SELECTED_TASKS+=("$task")
                ;;
            "")
                ;;
            *)
                echo "Unknown task: $task. Valid tasks: reconstruction,generation,generation_wrist" >&2
                exit 2
                ;;
        esac
    done
    if (( ${#SELECTED_TASKS[@]} == 0 )); then
        echo "--tasks selected no tasks." >&2
        exit 2
    fi
}

task_mode() {
    case "$1" in
        reconstruction) printf '%s' "reconstruction" ;;
        generation) printf '%s' "generation" ;;
        generation_wrist) printf '%s' "generation_wrist" ;;
    esac
}

task_geometry_source() {
    case "$1" in
        reconstruction) printf '%s' "incam" ;;
        generation) printf '%s' "world_raw" ;;
        generation_wrist) printf '%s' "world_raw" ;;
    esac
}

task_translation_source() {
    case "$1" in
        reconstruction) printf '%s' "" ;;
        generation) printf '%s' "pred_global_orient_gv" ;;
        generation_wrist) printf '%s' "pred_global_orient_gv" ;;
    esac
}

task_work_dir() {
    printf '%s/%s' "$WORK_DIR" "$1"
}

task_render_dir() {
    printf '%s/%s_render' "$WORK_DIR" "$1"
}

task_video_path() {
    printf '%s/%s.mp4' "$SEQ_DIR" "$1"
}

write_manifest() {
    local status="$1"
    local failed_step="${2:-}"
    local exit_code="${3:-0}"
    local task_args=()
    local task
    if [[ "$DRY_RUN" == "1" ]]; then
        return
    fi
    for task in "${SELECTED_TASKS[@]}"; do
        task_args+=("$task" "$(task_video_path "$task")" "$(task_work_dir "$task")")
    done
    "$PYTHON_BIN" - "$MANIFEST_PATH" "$status" "$failed_step" "$exit_code" \
        "$CKPT_PATH" "$H5_PATH" "${DATASET:-}" "${SPLIT:-}" "${SEQ:-}" \
        "$DEVICE" "$CONFIG_NAME" "$EXP" "$RECONSTRUCTION_INFERENCE_MODE" \
        "$SEQ_DIR" "$WORK_DIR" "$LOG_DIR" \
        "${task_args[@]}" <<'PY'
import json
import sys
from pathlib import Path

(
    manifest_path,
    status,
    failed_step,
    exit_code,
    ckpt_path,
    h5_path,
    dataset,
    split,
    seq,
    device,
    config_name,
    exp,
    reconstruction_inference_mode,
    output_dir,
    work_dir,
    logs_dir,
    *task_triplets,
) = sys.argv[1:]

tasks = []
videos = {}
work_dirs = {}
for idx in range(0, len(task_triplets), 3):
    task, video, task_work_dir = task_triplets[idx:idx + 3]
    tasks.append(task)
    videos[task] = video
    work_dirs[task] = task_work_dir

payload = {
    "status": status,
    "failed_step": failed_step or None,
    "exit_code": int(exit_code),
    "ckpt_path": ckpt_path,
    "h5_path": h5_path,
    "dataset": dataset,
    "split": split,
    "seq": seq,
    "device": device,
    "config_name": config_name,
    "exp": exp,
    "reconstruction_inference_mode": reconstruction_inference_mode,
    "output_dir": output_dir,
    "tasks": tasks,
    "videos": videos,
    "work_dir": work_dir,
    "work_dirs": work_dirs,
    "logs_dir": logs_dir,
}
path = Path(manifest_path)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, indent=2) + "\n")
PY
}

run_step() {
    local step="$1"
    shift
    CURRENT_STEP="$step"

    echo "[$step] $(quote_cmd "$@")"
    if [[ "$DRY_RUN" == "1" ]]; then
        return
    fi

    mkdir -p "$LOG_DIR"
    {
        echo "[$step]"
        quote_cmd "$@"
        echo
    } >> "$COMMAND_LOG"
    "$@" > "$LOG_DIR/${step}.log" 2>&1
}

copy_task_video() {
    local task="$1"
    local render_dir
    local src
    local dst
    CURRENT_STEP="copy_${task}_video"
    render_dir="$(task_render_dir "$task")"
    src="$render_dir/render_overlay.mp4"
    dst="$(task_video_path "$task")"

    echo "[copy_${task}_video] $src -> $dst"
    if [[ "$DRY_RUN" == "1" ]]; then
        return
    fi
    if [[ ! -f "$src" ]]; then
        echo "Expected rendered video not found: $src" >&2
        exit 1
    fi
    cp "$src" "$dst"
}

run_task() {
    local task="$1"
    local mode
    local demo_dir
    local render_dir
    local geometry_source
    local translation_source
    local demo_cmd
    local render_cmd

    mode="$(task_mode "$task")"
    demo_dir="$(task_work_dir "$task")"
    render_dir="$(task_render_dir "$task")"
    geometry_source="$(task_geometry_source "$task")"
    translation_source="$(task_translation_source "$task")"

    demo_cmd=(
        "$PYTHON_BIN" "script/demo.py"
        --h5-path "$H5_PATH"
        --ckpt-path "$CKPT_PATH"
        --out-dir "$demo_dir"
        --exact-out-dir
        --mode "$mode"
        --seed "$INFERENCE_SEED"
        --device "$DEVICE"
        --config-name "$CONFIG_NAME"
        --reconstruction-inference-mode "$RECONSTRUCTION_INFERENCE_MODE"
    )
    demo_cmd+=("${COMMON_MODEL_ARGS[@]}")
    if [[ -n "$GUIDANCE_SCALE" ]]; then
        demo_cmd+=(--guidance-scale "$GUIDANCE_SCALE")
    fi
    if [[ -n "$GENERATION_DIFFUSION_STEPS" ]]; then
        demo_cmd+=(--generation-diffusion-steps "$GENERATION_DIFFUSION_STEPS")
    fi
    if [[ "$CFG_STRICT_TEXT_UNCOND" == "1" ]]; then
        demo_cmd+=(--cfg-strict-text-uncond)
    elif [[ "$CFG_STRICT_TEXT_UNCOND" == "0" ]]; then
        demo_cmd+=(--no-cfg-strict-text-uncond)
    fi
    if [[ -n "$VISUAL_SIDECAR_ROOT" ]]; then
        demo_cmd+=(--visual-sidecar-root "$VISUAL_SIDECAR_ROOT")
    fi
    run_step "demo_${task}" "${demo_cmd[@]}"
    if [[ "$SKIP_RENDER" == "1" ]]; then
        echo "[render_${task}] skipped by EVAL_SKIP_RENDER=1"
        return
    fi

    render_cmd=(
        "$PYTHON_BIN" "demo/render_only.py"
        --data-dir "$demo_dir"
        --out-dir "$render_dir"
        --exact-out-dir
        --render-all
        --overlay
        --no-save-rgb
        --no-save-joints
        --camera-mode "$CAMERA_MODE"
        --geometry-source "$geometry_source"
        --fps "$FPS"
        --render-device "$RENDER_DEVICE"
        --render-scale "$RENDER_SCALE"
    )
    if [[ -n "$translation_source" ]]; then
        render_cmd+=(--translation-rollout-source "$translation_source")
    fi
    if [[ -n "$RGB_ROOT" ]]; then
        render_cmd+=(--rgb-root "$RGB_ROOT")
    fi
    case "$RENDER_SHOW_GT" in
        0|false|False|FALSE)
            render_cmd+=(--no-show-gt)
            ;;
        1|true|True|TRUE)
            render_cmd+=(--show-gt)
            ;;
        auto|"")
            ;;
        *)
            echo "EVAL_RENDER_SHOW_GT must be auto, 0, or 1; got: $RENDER_SHOW_GT" >&2
            exit 2
            ;;
    esac
    if [[ "$task" == "reconstruction" && "$RECONSTRUCTION_PER_FRAME_BACKGROUND" == "1" ]]; then
        echo "[render_${task}] background=matching_per_frame_rgb"
    elif [[ "$USE_FIRST_IMAGE_BACKGROUND" == "1" ]]; then
        render_cmd+=(--use-first-image-background)
    fi
    run_step "render_${task}" "${render_cmd[@]}"
    copy_task_video "$task"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt-path)
            require_value "$1" "${2:-}"
            CKPT_PATH="$2"
            shift 2
            ;;
        --h5-path)
            require_value "$1" "${2:-}"
            H5_PATH="$2"
            shift 2
            ;;
        --dataset)
            require_value "$1" "${2:-}"
            DATASET="$2"
            shift 2
            ;;
        --split)
            require_value "$1" "${2:-}"
            SPLIT="$2"
            shift 2
            ;;
        --seq)
            require_value "$1" "${2:-}"
            SEQ="$2"
            shift 2
            ;;
        --packages-root)
            require_value "$1" "${2:-}"
            PACKAGES_ROOT="$2"
            shift 2
            ;;
        --hot3d-root)
            require_value "$1" "${2:-}"
            HOT3D_ROOT="$2"
            shift 2
            ;;
        --out-root)
            require_value "$1" "${2:-}"
            OUT_ROOT="$2"
            shift 2
            ;;
        --run-name)
            require_value "$1" "${2:-}"
            RUN_NAME="$2"
            shift 2
            ;;
        --tasks)
            require_value "$1" "${2:-}"
            TASKS_CSV="$2"
            shift 2
            ;;
        --device)
            require_value "$1" "${2:-}"
            DEVICE="$2"
            shift 2
            ;;
        --config-name)
            require_value "$1" "${2:-}"
            CONFIG_NAME="$2"
            shift 2
            ;;
        --exp)
            require_value "$1" "${2:-}"
            EXP="$2"
            shift 2
            ;;
        --reconstruction-inference-mode)
            require_value "$1" "${2:-}"
            case "$2" in
                regression|diffusion)
                    RECONSTRUCTION_INFERENCE_MODE="$2"
                    ;;
                *)
                    echo "--reconstruction-inference-mode must be regression or diffusion; got: $2" >&2
                    exit 2
                    ;;
            esac
            shift 2
            ;;
        --visual-sidecar-root)
            require_value "$1" "${2:-}"
            VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --rgb-root)
            require_value "$1" "${2:-}"
            RGB_ROOT="$2"
            shift 2
            ;;
        --fps)
            require_value "$1" "${2:-}"
            FPS="$2"
            shift 2
            ;;
        --render-device)
            require_value "$1" "${2:-}"
            RENDER_DEVICE="$2"
            shift 2
            ;;
        --render-scale)
            require_value "$1" "${2:-}"
            RENDER_SCALE="$2"
            shift 2
            ;;
        --camera-mode)
            require_value "$1" "${2:-}"
            CAMERA_MODE="$2"
            shift 2
            ;;
        --use-first-image-background)
            USE_FIRST_IMAGE_BACKGROUND=1
            shift
            ;;
        --reconstruction-per-frame-background)
            RECONSTRUCTION_PER_FRAME_BACKGROUND=1
            shift
            ;;
        --no-reconstruction-per-frame-background)
            RECONSTRUCTION_PER_FRAME_BACKGROUND=0
            shift
            ;;
        --text-local-files-only)
            TEXT_LOCAL_FILES_ONLY=1
            shift
            ;;
        --scene-local-repo-path|--scene-local-checkpoint-path|--text-local-pretrained-path|--text-cache-dir)
            require_value "$1" "${2:-}"
            EXTRA_MODEL_ARGS+=("$1" "$2")
            shift 2
            ;;
        --full-eval)
            TASKS_CSV="reconstruction,generation,generation_wrist"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --mode|--sensitivity-mode|--world-raw-translation-rollout-source|--demo-text|--text|--text-file|--sensitivity-max-frames|--world-max-frames|--bbx-random-cases|--bbx-hands|--bbx-json)
            require_value "$1" "${2:-}"
            shift 2
            ;;
        --include-default-texts|--no-default-texts|--no-include-sample-text|--bbx-condition|--skip-demo|--skip-render-incam|--skip-generation-cliffcam|--skip-render-world|--render-world-raw-overlay|--skip-sample-hybrid-overlay|--skip-sensitivity|--skip-sensitivity-render|--keep-intermediates)
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$RECONSTRUCTION_INFERENCE_MODE" in
    regression|diffusion)
        ;;
    *)
        echo "RECONSTRUCTION_INFERENCE_MODE must be regression or diffusion; got: $RECONSTRUCTION_INFERENCE_MODE" >&2
        exit 2
        ;;
esac

if [[ ! "$RECONSTRUCTION_PER_FRAME_BACKGROUND" =~ ^[01]$ ]]; then
    echo "RECONSTRUCTION_PER_FRAME_BACKGROUND must be 0 or 1; got: $RECONSTRUCTION_PER_FRAME_BACKGROUND" >&2
    exit 2
fi
if [[ ! "$SKIP_RENDER" =~ ^[01]$ ]]; then
    echo "EVAL_SKIP_RENDER must be 0 or 1; got: $SKIP_RENDER" >&2
    exit 2
fi
if [[ -n "$CFG_STRICT_TEXT_UNCOND" && ! "$CFG_STRICT_TEXT_UNCOND" =~ ^[01]$ ]]; then
    echo "EVAL_CFG_STRICT_TEXT_UNCOND must be empty, 0, or 1; got: $CFG_STRICT_TEXT_UNCOND" >&2
    exit 2
fi
if ! awk -v value="$RENDER_SCALE" 'BEGIN { exit !(value + 0 > 0) }'; then
    echo "--render-scale must be > 0; got: $RENDER_SCALE" >&2
    exit 2
fi

parse_tasks "$TASKS_CSV"

if [[ -z "$CKPT_PATH" ]]; then
    usage >&2
    exit 2
fi
resolve_h5_path
if [[ ! -f "$H5_PATH" && "$DRY_RUN" == "0" ]]; then
    echo "H5 file not found: $H5_PATH" >&2
    exit 1
fi

if [[ -z "$DATASET" ]]; then
    parent_name="$(basename "$(dirname "$H5_PATH")")"
    if [[ "$parent_name" == "train" || "$parent_name" == "val" || "$parent_name" == "test" ]]; then
        DATASET="$(basename "$(dirname "$(dirname "$H5_PATH")")")"
        SPLIT="$parent_name"
    fi
fi
if [[ -z "$SEQ" ]]; then
    SEQ="$(basename "$H5_PATH" .h5)"
    SEQ="${SEQ#seq_}"
fi

CKPT_NAME="$(infer_ckpt_dir_name "$CKPT_PATH")"
SEQ_NAME="$(sanitize_name "$(basename "$H5_PATH")")"
if [[ -n "$RUN_NAME" ]]; then
    CKPT_NAME="$(sanitize_name "$RUN_NAME")"
fi

RUN_DIR="$OUT_ROOT/$CKPT_NAME"
SEQ_DIR="$RUN_DIR/$SEQ_NAME"
WORK_DIR="$SEQ_DIR/.work"
LOG_DIR="$SEQ_DIR/logs"
COMMAND_LOG="$LOG_DIR/commands.txt"
MANIFEST_PATH="$SEQ_DIR/manifest.json"
CURRENT_STEP="initialization"

on_error() {
    local exit_code=$?
    echo "Failed at step: $CURRENT_STEP. See $LOG_DIR/${CURRENT_STEP}.log" >&2
    write_manifest "failed" "$CURRENT_STEP" "$exit_code"
    exit "$exit_code"
}
trap on_error ERR

if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$WORK_DIR" "$LOG_DIR" "$SEQ_DIR"
    : > "$COMMAND_LOG"
fi

COMMON_MODEL_ARGS=("${EXTRA_MODEL_ARGS[@]}")
if [[ "$TEXT_LOCAL_FILES_ONLY" == "1" ]]; then
    COMMON_MODEL_ARGS+=(--text-local-files-only)
fi
if [[ -n "$EXP" ]]; then
    COMMON_MODEL_ARGS+=(--exp "$EXP")
fi

echo "Tasks: ${SELECTED_TASKS[*]}"
for task in "${SELECTED_TASKS[@]}"; do
    run_task "$task"
done

write_manifest "ok" "" "0"
if [[ "$SKIP_RENDER" == "0" ]]; then
    echo "Evaluation videos:"
    for task in "${SELECTED_TASKS[@]}"; do
        echo "  $task: $(task_video_path "$task")"
    done
fi
echo "Evaluation output: $SEQ_DIR"
