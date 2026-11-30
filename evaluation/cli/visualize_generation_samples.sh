#!/usr/bin/env bash
set -euo pipefail

CALLER_DIR="$PWD"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/checkpoint_utils.sh"

RUNS_ROOT="${RUNS_ROOT:-/inspire/hdd/global_user/ky26130/outputs/runs}"
PACKAGES_ROOT="${PACKAGES_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego}"
HOT3D_ROOT="${HOT3D_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d}"
ARCTIC_STAGING_ROOT="${ARCTIC_STAGING_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/arctic_abs40_min60_20260807}"
ARCTIC_ROOT="${ARCTIC_ROOT:-$ARCTIC_STAGING_ROOT/ego/arctic}"
OUT_ROOT="${OUT_ROOT:-/inspire/hdd/global_user/ky26130/outputs/eval_out_generation_samples}"
PYTHON_BIN="${PYTHON:-python}"
export PYTHON="$PYTHON_BIN"
GPU_IDS="${GPU_IDS:-0,1}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
SAMPLES_PER_DATASET="${SAMPLES_PER_DATASET:-12}"
SEED="${SEED:-20260729}"
RENDER_SCALE="${RENDER_SCALE:-0.5}"
VISUALIZATION="${GENERATION_VISUALIZATION:-web}"
VISUAL_CONDITION="${VISUAL_CONDITION:-yolo}"
PER_FRAME_BACKGROUND="${PER_FRAME_BACKGROUND:-1}"
VIDEO_RGB_ROOT="${VIDEO_RGB_ROOT:-/inspire/dataset/mano-hand/rgb}"
DATASET_SPECS="${DATASET_SPECS:-hot3d:test,oakink2clip:train,taco:train,h2o:train,hoi4d:train,arctic:train}"
YOLO_VISUAL_SIDECAR_ROOT="${YOLO_VISUAL_SIDECAR_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_yolo_h5}"
HOT3D_YOLO_VISUAL_SIDECAR_ROOT="${HOT3D_YOLO_VISUAL_SIDECAR_ROOT:-}"
GTAUG_VISUAL_SIDECAR_ROOT="${GTAUG_VISUAL_SIDECAR_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_gtaug_h5}"
HOT3D_GTAUG_VISUAL_SIDECAR_ROOT="${HOT3D_GTAUG_VISUAL_SIDECAR_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_gtaug_h5_hot3d_left_refit}"
ARCTIC_YOLO_VISUAL_SIDECAR_ROOT="${ARCTIC_YOLO_VISUAL_SIDECAR_ROOT:-$ARCTIC_STAGING_ROOT/hamer_yolo_h5}"
ARCTIC_GTAUG_VISUAL_SIDECAR_ROOT="${ARCTIC_GTAUG_VISUAL_SIDECAR_ROOT:-$ARCTIC_STAGING_ROOT/hamer_gtaug_h5}"

RUN_NAME=""
EPOCHS=""
CHECKPOINTS=""
CKPT_PATH=""
TASKS_CSV="${EVALUATE_TASKS_CSV:-generation,generation_wrist}"
if [[ "${EVAL_SKIP_RENDER:-0}" == "1" && -z "${GENERATION_VISUALIZATION+x}" ]]; then
    VISUALIZATION="none"
fi
WEB_MAX_DISPLAY_POINTS="${WEB_MAX_DISPLAY_POINTS:-50000}"
WEB_SCENE_CROP_MARGIN="${WEB_SCENE_CROP_MARGIN:-0.25}"
WEB_EXCLUDE_GT_HAND_RADIUS_MM="${WEB_EXCLUDE_GT_HAND_RADIUS_MM:-8.0}"
WEB_FPS="${WEB_FPS:-30}"
C0_ROLLOUT_METRICS=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage:
  bash visualize_generation_samples.sh --run-name NAME --epochs LIST [options]
  bash visualize_generation_samples.sh --ckpt PATH [options]

Runs selected evaluation tasks on a deterministic random sample from each
configured dataset split. The selected sequence manifest is saved under OUT_ROOT.

Checkpoint selection (choose one form):
  --ckpt PATH               Direct checkpoint path, including recovery/step*.ckpt.
                            Infers the run; alias: --ckpt-path. Cannot be combined
                            with --run-name, --epochs, or --checkpoints.
  --run-name NAME
  --epochs LIST             For example 144 or 49,99,144.
                            Alternatively pass --checkpoints LIST, with names
                            relative to checkpoints/, e.g. recovery/step00140000.ckpt.

Options:
  --samples-per-dataset N   Default: 12.
  --seed N                  Default: 20260729.
  --datasets LIST           dataset:split entries. Default:
                            hot3d:test,oakink2clip:train,taco:train,h2o:train,
                            hoi4d:train,arctic:train
  --visual-condition MODE   base, yolo, or gtaug. Default: yolo.
  --tasks LIST              Tasks passed to evaluate_ckpt.sh. Default:
                            generation,generation_wrist. Use reconstruction for
                            direct-vs-c0-rollout pose evaluation.
  --visualization MODE      web, overlay, both, or none. Default: web.
                            web places the predicted hand sequence in the fixed
                            first-frame point cloud; overlay is the legacy MP4.
  --skip-render             Compatibility alias for --visualization none.
  --web-max-points N        Maximum displayed point-cloud points. Default: 50000.
  --web-scene-crop-margin M Point-cloud crop margin in meters. Default: 0.25.
  --web-exclude-gt-hand-radius-mm MM
                            Remove frame-0 points close to the GT hand surface.
                            Default: 8.0; use 0 to disable.
  --web-fps VALUE           Web playback FPS. Default: 30.
  --c0-rollout-metrics      After reconstruction, aggregate direct vs c0-rollout
                            translation/rotation errors (requires --epochs).
  --per-frame-background    Overlay prediction and GT meshes on matching RGB frames
                            from the source video. This is the default.
  --first-frame-background  Reuse frame 0 as a static background.
  --video-rgb-root DIR      Materialized RGB frames used by the video overlay.
                            Default: /inspire/dataset/mano-hand/rgb.
  --render-scale VALUE      Default: 0.5.
  --parallel N              Default: 2.
  --gpus LIST               Default: 0,1.
  --runs-root DIR
  --packages-root DIR       Root for non-HOT3D/non-ARCTIC datasets. Default:
                            /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego
  --hot3d-root DIR         HOT3D dataset directory containing train/test.
                           Default: v6 HOT3D left-refit package.
  --arctic-root DIR        ARCTIC directory containing train/test.
                           Default: abs40/min60 staging package.
  --yolo-sidecar-root DIR  Shared YOLO sidecars for all datasets except overrides.
  --hot3d-yolo-sidecar-root DIR
                           HOT3D-only YOLO override; also accepts the environment
                           variable HOT3D_YOLO_VISUAL_SIDECAR_ROOT. Defaults to
                           --yolo-sidecar-root.
  --hot3d-gtaug-sidecar-root DIR
  --arctic-yolo-sidecar-root DIR
  --arctic-gtaug-sidecar-root DIR
  --out-root DIR
  --dry-run

Example:
  bash visualize_generation_samples.sh \
    --run-name my_run --epochs 144 --samples-per-dataset 16 \
    --parallel 8 --gpus 0,1,2,3,4,5,6,7
EOF
}

require_value() {
    local option="$1"
    local value="${2:-}"
    [[ -n "$value" ]] || { echo "Missing value for $option" >&2; exit 2; }
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt|--ckpt-path)
            require_value "$1" "${2:-}"
            CKPT_PATH="$2"
            [[ "$CKPT_PATH" == /* ]] || CKPT_PATH="$CALLER_DIR/$CKPT_PATH"
            shift 2
            ;;
        --run-name)
            require_value "$1" "${2:-}"
            RUN_NAME="$2"
            shift 2
            ;;
        --epochs)
            require_value "$1" "${2:-}"
            EPOCHS="$2"
            CHECKPOINTS=""
            shift 2
            ;;
        --checkpoints)
            require_value "$1" "${2:-}"
            CHECKPOINTS="$2"
            EPOCHS=""
            shift 2
            ;;
        --samples-per-dataset)
            require_value "$1" "${2:-}"
            SAMPLES_PER_DATASET="$2"
            shift 2
            ;;
        --seed)
            require_value "$1" "${2:-}"
            SEED="$2"
            shift 2
            ;;
        --datasets)
            require_value "$1" "${2:-}"
            DATASET_SPECS="$2"
            shift 2
            ;;
        --visual-condition)
            require_value "$1" "${2:-}"
            VISUAL_CONDITION="$2"
            shift 2
            ;;
        --tasks)
            require_value "$1" "${2:-}"
            TASKS_CSV="$2"
            shift 2
            ;;
        --visualization)
            require_value "$1" "${2:-}"
            VISUALIZATION="$2"
            shift 2
            ;;
        --skip-render)
            VISUALIZATION="none"
            shift
            ;;
        --web-max-points)
            require_value "$1" "${2:-}"
            WEB_MAX_DISPLAY_POINTS="$2"
            shift 2
            ;;
        --web-scene-crop-margin)
            require_value "$1" "${2:-}"
            WEB_SCENE_CROP_MARGIN="$2"
            shift 2
            ;;
        --web-exclude-gt-hand-radius-mm)
            require_value "$1" "${2:-}"
            WEB_EXCLUDE_GT_HAND_RADIUS_MM="$2"
            shift 2
            ;;
        --web-fps)
            require_value "$1" "${2:-}"
            WEB_FPS="$2"
            shift 2
            ;;
        --c0-rollout-metrics)
            C0_ROLLOUT_METRICS=1
            shift
            ;;
        --per-frame-background)
            PER_FRAME_BACKGROUND=1
            shift
            ;;
        --first-frame-background)
            PER_FRAME_BACKGROUND=0
            shift
            ;;
        --video-rgb-root)
            require_value "$1" "${2:-}"
            VIDEO_RGB_ROOT="$2"
            shift 2
            ;;
        --render-scale)
            require_value "$1" "${2:-}"
            RENDER_SCALE="$2"
            shift 2
            ;;
        --parallel)
            require_value "$1" "${2:-}"
            MAX_PARALLEL="$2"
            shift 2
            ;;
        --gpus)
            require_value "$1" "${2:-}"
            GPU_IDS="$2"
            shift 2
            ;;
        --runs-root)
            require_value "$1" "${2:-}"
            RUNS_ROOT="$2"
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
        --arctic-root)
            require_value "$1" "${2:-}"
            ARCTIC_ROOT="$2"
            shift 2
            ;;
        --arctic-yolo-sidecar-root)
            require_value "$1" "${2:-}"
            ARCTIC_YOLO_VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --yolo-sidecar-root)
            require_value "$1" "${2:-}"
            YOLO_VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --hot3d-yolo-sidecar-root)
            require_value "$1" "${2:-}"
            HOT3D_YOLO_VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --hot3d-gtaug-sidecar-root)
            require_value "$1" "${2:-}"
            HOT3D_GTAUG_VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --arctic-gtaug-sidecar-root)
            require_value "$1" "${2:-}"
            ARCTIC_GTAUG_VISUAL_SIDECAR_ROOT="$2"
            shift 2
            ;;
        --out-root)
            require_value "$1" "${2:-}"
            OUT_ROOT="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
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

if [[ -n "$CKPT_PATH" ]]; then
    [[ -z "$RUN_NAME" && -z "$EPOCHS" && -z "$CHECKPOINTS" ]] || {
        echo "--ckpt cannot be combined with --run-name, --epochs, or --checkpoints" >&2
        exit 2
    }
    [[ -f "$CKPT_PATH" ]] || { echo "Checkpoint not found: $CKPT_PATH" >&2; exit 1; }
    CKPT_PATH="$(realpath "$CKPT_PATH")"
    VISUALIZATION_RUN_DIR="$(checkpoint_run_dir "$CKPT_PATH")"
    RUN_NAME="$(basename "$VISUALIZATION_RUN_DIR")"
else
    [[ -n "$RUN_NAME" ]] || { echo "Pass --ckpt or --run-name" >&2; exit 2; }
    [[ -n "$EPOCHS" || -n "$CHECKPOINTS" ]] \
        || { echo "Pass --epochs or --checkpoints with --run-name" >&2; exit 2; }
fi
if [[ "$C0_ROLLOUT_METRICS" == "1" ]]; then
    [[ -n "$EPOCHS" ]] \
        || { echo "--c0-rollout-metrics currently requires --epochs" >&2; exit 2; }
    [[ ",${TASKS_CSV// /}," == *",reconstruction,"* ]] \
        || { echo "--c0-rollout-metrics requires --tasks reconstruction" >&2; exit 2; }
fi
[[ "$SAMPLES_PER_DATASET" =~ ^[1-9][0-9]*$ ]] \
    || { echo "--samples-per-dataset must be positive" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] \
    || { echo "--parallel must be positive" >&2; exit 2; }
[[ "$WEB_MAX_DISPLAY_POINTS" =~ ^[1-9][0-9]*$ ]] \
    || { echo "--web-max-points must be positive" >&2; exit 2; }
awk -v value="$WEB_FPS" 'BEGIN { exit !(value + 0 > 0) }' \
    || { echo "--web-fps must be > 0" >&2; exit 2; }
awk -v value="$WEB_EXCLUDE_GT_HAND_RADIUS_MM" 'BEGIN { exit !(value + 0 >= 0) }' \
    || { echo "--web-exclude-gt-hand-radius-mm must be >= 0" >&2; exit 2; }
[[ "$PER_FRAME_BACKGROUND" =~ ^[01]$ ]] \
    || { echo "PER_FRAME_BACKGROUND must be 0 or 1" >&2; exit 2; }
case "$VISUALIZATION" in
    web)
        SKIP_OVERLAY=1
        EXPORT_WEB=1
        ;;
    overlay)
        SKIP_OVERLAY=0
        EXPORT_WEB=0
        ;;
    both)
        SKIP_OVERLAY=0
        EXPORT_WEB=1
        ;;
    none)
        SKIP_OVERLAY=1
        EXPORT_WEB=0
        ;;
    *)
        echo "--visualization must be web, overlay, both, or none" >&2
        exit 2
        ;;
esac
if [[ "$SKIP_OVERLAY" == "0" && "$PER_FRAME_BACKGROUND" == "1" && ! -d "$VIDEO_RGB_ROOT" ]]; then
    echo "Video RGB root not found: $VIDEO_RGB_ROOT" >&2
    exit 1
fi
if [[ "$DATASET_SPECS" == *"hot3d:"* && ! -d "$HOT3D_ROOT" ]]; then
    echo "HOT3D root not found: $HOT3D_ROOT" >&2
    exit 1
fi

WEB_TASKS=()
normalized_tasks="${TASKS_CSV//,/ }"
for task in $normalized_tasks; do
    case "$task" in
        generation|generation_wrist)
            WEB_TASKS+=("$task")
            ;;
    esac
done
if [[ "$EXPORT_WEB" == "1" && ${#WEB_TASKS[@]} -eq 0 ]]; then
    echo "--visualization $VISUALIZATION requires generation or generation_wrist in --tasks" >&2
    exit 2
fi

find_visualization_run_dir() {
    local candidate="$RUNS_ROOT/$RUN_NAME"
    local fallback_root
    if [[ -d "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return
    fi
    for fallback_root in \
        /inspire/hdd/global_user/ky26130/outputs/runs \
        /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/outputs/runs; do
        candidate="$fallback_root/$RUN_NAME"
        if [[ -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    echo "Run directory not found for RUN_NAME=$RUN_NAME" >&2
    return 1
}

sanitize_output_name() {
    local value="$1"
    value="${value%.*}"
    value="$(printf '%s' "$value" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/^_*//; s/_*$//')"
    [[ -n "$value" ]] || value="run"
    printf '%s' "$value"
}

evaluation_output_name() {
    local path="$1"
    local relative
    local checkpoint_dir
    local run_name
    local checkpoint_label
    if [[ "$path" == */runs/* ]]; then
        relative="${path#*/runs/}"
        run_name="${relative%%/*}"
    else
        checkpoint_dir="$(checkpoint_run_dir "$path")"
        run_name="$(basename "$checkpoint_dir")"
    fi
    checkpoint_label="$(checkpoint_label_from_path "$path")"
    printf '%s__%s' \
        "$(sanitize_output_name "$run_name")" \
        "$(sanitize_output_name "$checkpoint_label")"
}

CHECKPOINT_NAMES_FOR_WEB=()
EPOCHS_FOR_WEB=()
if [[ -n "$EPOCHS" ]]; then
    normalized_values="${EPOCHS//,/ }"
    read -r -a EPOCHS_FOR_WEB <<< "$normalized_values"
else
    normalized_values="${CHECKPOINTS//,/ }"
    read -r -a CHECKPOINT_NAMES_FOR_WEB <<< "$normalized_values"
fi
if [[ -n "$CKPT_PATH" ]]; then
    RESOLVED_CHECKPOINTS_FOR_WEB=("$CKPT_PATH")
else
    VISUALIZATION_RUN_DIR="$(find_visualization_run_dir)"
    resolve_checkpoint_paths \
        "$VISUALIZATION_RUN_DIR" \
        CHECKPOINT_NAMES_FOR_WEB \
        EPOCHS_FOR_WEB \
        RESOLVED_CHECKPOINTS_FOR_WEB
fi
EVAL_OUTPUT_NAMES=()
for checkpoint_path in "${RESOLVED_CHECKPOINTS_FOR_WEB[@]}"; do
    EVAL_OUTPUT_NAMES+=("$(evaluation_output_name "$checkpoint_path")")
done
WEB_INDEXES=()
if [[ "$DATASET_SPECS" == *"arctic:"* && ! -d "$ARCTIC_ROOT" ]]; then
    echo "ARCTIC root not found: $ARCTIC_ROOT" >&2
    exit 1
fi

case "$VISUAL_CONDITION" in
    base)
        VISUAL_SIDECAR_ROOT=""
        HOT3D_VISUAL_SIDECAR_ROOT=""
        ARCTIC_VISUAL_SIDECAR_ROOT=""
        ;;
    yolo)
        VISUAL_SIDECAR_ROOT="$YOLO_VISUAL_SIDECAR_ROOT"
        HOT3D_VISUAL_SIDECAR_ROOT="${HOT3D_YOLO_VISUAL_SIDECAR_ROOT:-$YOLO_VISUAL_SIDECAR_ROOT}"
        ARCTIC_VISUAL_SIDECAR_ROOT="$ARCTIC_YOLO_VISUAL_SIDECAR_ROOT"
        ;;
    gtaug)
        VISUAL_SIDECAR_ROOT="$GTAUG_VISUAL_SIDECAR_ROOT"
        HOT3D_VISUAL_SIDECAR_ROOT="$HOT3D_GTAUG_VISUAL_SIDECAR_ROOT"
        ARCTIC_VISUAL_SIDECAR_ROOT="$ARCTIC_GTAUG_VISUAL_SIDECAR_ROOT"
        ;;
    *)
        echo "--visual-condition must be base, yolo, or gtaug" >&2
        exit 2
        ;;
esac
if [[ "$DATASET_SPECS" == *"arctic:"* && -n "$ARCTIC_VISUAL_SIDECAR_ROOT" \
      && ! -d "$ARCTIC_VISUAL_SIDECAR_ROOT" ]]; then
    echo "ARCTIC visual sidecar root not found: $ARCTIC_VISUAL_SIDECAR_ROOT" >&2
    exit 1
fi

selection_tag="${RUN_NAME}__seed${SEED}__n${SAMPLES_PER_DATASET}"
SELECTION_JSON="$OUT_ROOT/selections/${selection_tag}.json"
SELECTION_TSV="${SELECTION_JSON%.json}.tsv"
selector_cmd=(
    "$PYTHON_BIN" script/select_generation_visualization_samples.py
    --packages-root "$PACKAGES_ROOT"
    --datasets "$DATASET_SPECS"
    --samples-per-dataset "$SAMPLES_PER_DATASET"
    --seed "$SEED"
    --out-json "$SELECTION_JSON"
    --dataset-root "hot3d=$HOT3D_ROOT"
)
if [[ "$DATASET_SPECS" == *"arctic:"* ]]; then
    selector_cmd+=(--dataset-root "arctic=$ARCTIC_ROOT")
fi
if [[ -n "$VISUAL_SIDECAR_ROOT" ]]; then
    selector_cmd+=(--visual-sidecar-root "$VISUAL_SIDECAR_ROOT")
fi
if [[ "$DATASET_SPECS" == *"arctic:"* && -n "$ARCTIC_VISUAL_SIDECAR_ROOT" ]]; then
    selector_cmd+=(
        --visual-sidecar-override
        "arctic=$ARCTIC_VISUAL_SIDECAR_ROOT"
    )
fi
if [[ "$DATASET_SPECS" == *"hot3d:"* && -n "$HOT3D_VISUAL_SIDECAR_ROOT" ]]; then
    selector_cmd+=(
        --visual-sidecar-override
        "hot3d=$HOT3D_VISUAL_SIDECAR_ROOT"
    )
fi

echo "Selecting samples:"
printf '  %q' "${selector_cmd[@]}"
printf '\n'
mkdir -p "$(dirname "$SELECTION_JSON")"
"${selector_cmd[@]}" > "$SELECTION_TSV"
mapfile -t selections < "$SELECTION_TSV"
echo "Selection manifest: $SELECTION_JSON"

for row in "${selections[@]}"; do
    IFS=$'\t' read -r dataset split sequence_ids <<< "$row"
    if [[ "$dataset" == "hot3d" ]]; then
        data_root="$HOT3D_ROOT"
    elif [[ "$dataset" == "arctic" ]]; then
        data_root="$ARCTIC_ROOT"
    else
        data_root="$PACKAGES_ROOT/$dataset"
    fi
    cmd=(
        bash "$ROOT_DIR/eval_oi2clip.sh"
        --run "$RUN_NAME"
        --dataset "$dataset"
        --data-root "$data_root"
        --no-test
        --no-val
        --no-train
        "--$split" "$sequence_ids"
        --runs-root "$RUNS_ROOT"
        --out-root "$OUT_ROOT"
        --parallel "$MAX_PARALLEL"
        --gpus "$GPU_IDS"
    )
    if [[ -n "$CKPT_PATH" ]]; then
        cmd+=(--ckpt-path "$CKPT_PATH")
    elif [[ -n "$EPOCHS" ]]; then
        cmd+=(--epochs "$EPOCHS")
    else
        cmd+=(--checkpoints "$CHECKPOINTS")
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
        cmd+=(--dry-run)
    fi
    if [[ "$SKIP_OVERLAY" == "0" ]]; then
        if [[ "$PER_FRAME_BACKGROUND" == "1" ]]; then
            cmd+=(--no-first-image-background)
            # ARCTIC packages already carry valid source-frame image_paths. Its logical
            # eval split does not match the materialized RGB cache layout.
            if [[ "$dataset" != "arctic" ]]; then
                cmd+=(--rgb-root "$VIDEO_RGB_ROOT")
            fi
        else
            cmd+=(--use-first-image-background)
        fi
    fi

    dataset_visual_sidecar_root="$VISUAL_SIDECAR_ROOT"
    if [[ "$dataset" == "hot3d" ]]; then
        dataset_visual_sidecar_root="$HOT3D_VISUAL_SIDECAR_ROOT"
    elif [[ "$dataset" == "arctic" ]]; then
        dataset_visual_sidecar_root="$ARCTIC_VISUAL_SIDECAR_ROOT"
    fi

    echo
    echo "[$dataset/$split] selected: ${sequence_ids//,/ }"
    EVALUATE_TASKS="$TASKS_CSV" \
        EVAL_SKIP_RENDER="$SKIP_OVERLAY" \
        EVAL_RENDER_SCALE="$RENDER_SCALE" \
        VISUAL_SIDECAR_ROOT="$dataset_visual_sidecar_root" \
        "${cmd[@]}"

    if [[ "$EXPORT_WEB" == "1" ]]; then
        for eval_output_name in "${EVAL_OUTPUT_NAMES[@]}"; do
            eval_root="$OUT_ROOT/$dataset/$split/$eval_output_name"
            web_tasks_csv="$(IFS=,; echo "${WEB_TASKS[*]}")"
            web_cmd=(
                bash "$ROOT_DIR/visualize_generation_web.sh"
                "$eval_root"
                --tasks "$web_tasks_csv"
                --seq "$sequence_ids"
                --max-display-points "$WEB_MAX_DISPLAY_POINTS"
                --scene-crop-margin "$WEB_SCENE_CROP_MARGIN"
                --exclude-gt-hand-radius-mm "$WEB_EXCLUDE_GT_HAND_RADIUS_MM"
                --fps "$WEB_FPS"
                --force
            )
            if [[ "$DRY_RUN" == "1" ]]; then
                web_cmd+=(--dry-run)
            fi
            "${web_cmd[@]}"
            for task in "${WEB_TASKS[@]}"; do
                web_out_dir="$eval_root/${task}_contact_viewer"
                WEB_INDEXES+=("$web_out_dir/index.html")
            done
        done
    fi

    if [[ "$C0_ROLLOUT_METRICS" == "1" ]]; then
        normalized_epochs="${EPOCHS//,/ }"
        for epoch in $normalized_epochs; do
            epoch="${epoch#epoch}"
            eval_root="$OUT_ROOT/$dataset/$split/${RUN_NAME}__epoch$epoch"
            metrics_dir="$eval_root/metrics"
            metrics_json="$metrics_dir/c0_rollout_pose_comparison.json"
            metric_cmd=(
                "$PYTHON_BIN" script/eval_c0_rollout_metrics.py
                --eval-root "$eval_root"
                --prediction-name reconstruction
                --source prediction
                --anchor-source pred
                --dataset "$dataset"
                --device cpu
                --quiet
                --out-json "$metrics_json"
            )
            echo "Computing direct vs c0-rollout pose errors:"
            echo "  ${metric_cmd[*]}"
            if [[ "$DRY_RUN" == "0" ]]; then
                mkdir -p "$metrics_dir"
                "${metric_cmd[@]}"
            fi
        done
    fi
done

echo
echo "All selected evaluation jobs completed."
echo "Selection manifest: $SELECTION_JSON"
echo "Output root: $OUT_ROOT"
if (( ${#WEB_INDEXES[@]} > 0 )); then
    echo "Web viewers:"
    printf '  %s\n' "${WEB_INDEXES[@]}"
    echo "Serve them with:"
    printf '  %q -m http.server 8000 --directory %q\n' "$PYTHON_BIN" "$OUT_ROOT"
fi
