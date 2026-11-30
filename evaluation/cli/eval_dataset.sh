#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/checkpoint_utils.sh"

# Usually only these three settings need editing.
RUN_NAME="${RUN_NAME:-mix_20260620_170111}"
DATASET="${DATASET:-arctic}"
TEST_SEQS=()
TRAIN_SEQS=(0 18 86 209)
VAL_SEQS=()

# Empty means evaluate every .ckpt currently present in the run.
# CHECKPOINT_NAMES takes precedence over EPOCHS.
CHECKPOINT_NAMES=()
EPOCHS=(159 279 359 479)

RUNS_ROOT="${RUNS_ROOT:-/inspire/hdd/global_user/ky26130/outputs/runs}"
PACKAGES_ROOT="${PACKAGES_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5}"
DATA_ROOT="${DATA_ROOT:-}"
BATCH_OUT_ROOT="${BATCH_OUT_ROOT:-$ROOT_DIR/eval_out}"
EXP="${EXP:-}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
GPU_IDS="${GPU_IDS:-2,3}"
USE_FIRST_IMAGE_BACKGROUND="${USE_FIRST_IMAGE_BACKGROUND:-1}"
RUN_BBX_CONDITION="${RUN_BBX_CONDITION:-0}"
BBX_RANDOM_CASES="${BBX_RANDOM_CASES:-3}"
BBX_HANDS="${BBX_HANDS:-auto}"
BBX_JSON_FILES=()
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage:
  bash evaluation/cli/eval_dataset.sh --dataset <arctic|dexycb|hoi4d|hot3d|oakink1|oakink2clip|taco> [options]

The defaults are configured at the top of this file. Command-line options
temporarily override them:

  --run NAME              Run directory name under RUNS_ROOT.
  --dataset NAME          Dataset directory under PACKAGES_ROOT. Default: arctic.
  --test "0,40,80"        Test sequence ids. Replaces TEST_SEQS.
  --train "10,50,120"     Train sequence ids. Replaces TRAIN_SEQS.
  --val "0,20"            Validation sequence ids. Replaces VAL_SEQS.
  --no-test               Do not evaluate test sequences.
  --no-train              Do not evaluate train sequences.
  --no-val                Do not evaluate validation sequences.
  --checkpoints "last.ckpt,file.ckpt"
                          Evaluate only these checkpoint filenames.
  --epochs "4,9,14"      Select checkpoints by numeric epoch; 4 matches epoch04-*.ckpt.
  --exp NAME              Override checkpoint resolved_config.yaml inference.
  --runs-root DIR
  --packages-root DIR      Root containing dataset directories.
  --data-root DIR          Explicit root for the selected dataset.
  --out-root DIR           Batch output root. Split into DIR/dataset/split.
  --parallel N            Concurrent evaluate_ckpt.sh jobs. Default: 1.
  --gpus "0,1"            CUDA devices assigned to concurrent jobs.
  --use-first-image-background
                          Reuse frame-0 RGB behind every rendered frame (default).
  --no-first-image-background
                          Use matching per-frame RGBs; requires resolvable image paths.
  --bbx-condition         Run random bbox-condition comparison cases.
  --bbx-random-cases N    Default: 3.
  --bbx-hands MODE        auto, left, right, or both. Default: auto.
  --bbx-json PATH         Custom bbox trajectory JSON. Repeatable.
  --dry-run               Print the complete evaluation commands.
  -h, --help

Examples:
  bash my_eval.sh --run dexycb_20260609_072017 --test "0,40" --train "10"
  bash my_eval.sh --test 130 --no-train --checkpoints last.ckpt
  bash my_eval.sh --dataset hoi4d --train "0,86" --no-test --checkpoints last.ckpt
  bash my_eval.sh --dataset oakink2clip --val "0,20" --no-test --no-train
EOF
}

require_value() {
    if [[ -z "${2:-}" ]]; then
        echo "Missing value for $1" >&2
        exit 2
    fi
}

parse_list() {
    local value="$1"
    local -n output_ref="$2"
    value="${value//,/ }"
    read -r -a output_ref <<< "$value"
}

find_run_dir() {
    local candidate="$RUNS_ROOT/$RUN_NAME"
    if [[ -d "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return
    fi

    local fallback_roots=(
        "/inspire/hdd/global_user/ky26130/outputs/runs"
        "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/outputs/runs"
    )
    local root
    for root in "${fallback_roots[@]}"; do
        candidate="$root/$RUN_NAME"
        if [[ -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done

    echo "Run directory not found for RUN_NAME=$RUN_NAME" >&2
    exit 1
}

infer_exp_name() {
    local run_dir="$1"
    local note_path="$run_dir/experiment_note.txt"
    if [[ -f "$note_path" ]]; then
        awk -F': *' '/^exp_name:/ {print $2; exit}' "$note_path"
    fi
}

resolve_checkpoints() {
    resolve_checkpoint_paths "$1" CHECKPOINT_NAMES EPOCHS CHECKPOINT_PATHS
}

resolve_seq_path() {
    local split="$1"
    local seq="$2"
    if [[ "$seq" == */* || "$seq" == *.h5 ]]; then
        printf '%s\n' "$seq"
    else
        seq="${seq#seq_}"
        printf '%s/%s/seq_%s.h5\n' "$DATA_ROOT" "$split" "$seq"
    fi
}

run_one() {
    local gpu_id="$1"
    local ckpt_path="$2"
    local h5_path="$3"
    local split="$4"
    local seq="$5"
    local ckpt_label
    ckpt_label="$(checkpoint_label_from_path "$ckpt_path")"
    local cmd=(
        bash "$ROOT_DIR/evaluate_ckpt.sh"
        --ckpt-path "$ckpt_path"
        --h5-path "$h5_path"
        --out-root "$BATCH_OUT_ROOT/$DATASET/$split"
    )
    if [[ -n "$EXP" ]]; then
        cmd+=(--exp "$EXP")
    fi
    if [[ "$USE_FIRST_IMAGE_BACKGROUND" == "1" ]]; then
        cmd+=(--use-first-image-background)
    fi
    if [[ "$RUN_BBX_CONDITION" == "1" ]]; then
        cmd+=(--bbx-condition --bbx-random-cases "$BBX_RANDOM_CASES" --bbx-hands "$BBX_HANDS")
        for bbx_json in "${BBX_JSON_FILES[@]}"; do
            cmd+=(--bbx-json "$bbx_json")
        done
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
        cmd+=(--dry-run)
    fi

    printf '[batch] gpu=%s split=%s seq=%s ckpt=%s\n' \
        "$gpu_id" "$split" "$seq" "$ckpt_label"
    CUDA_VISIBLE_DEVICES="$gpu_id" "${cmd[@]}"
}

wait_for_batch() {
    local pid
    local failed=0
    for pid in "$@"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    if [[ "$failed" == "1" ]]; then
        echo "One or more parallel evaluation jobs failed." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run)
            require_value "$1" "${2:-}"
            RUN_NAME="$2"
            shift 2
            ;;
        --dataset)
            require_value "$1" "${2:-}"
            DATASET="$2"
            shift 2
            ;;
        --test)
            require_value "$1" "${2:-}"
            parse_list "$2" TEST_SEQS
            shift 2
            ;;
        --train)
            require_value "$1" "${2:-}"
            parse_list "$2" TRAIN_SEQS
            shift 2
            ;;
        --val)
            require_value "$1" "${2:-}"
            parse_list "$2" VAL_SEQS
            shift 2
            ;;
        --no-test)
            TEST_SEQS=()
            shift
            ;;
        --no-train)
            TRAIN_SEQS=()
            shift
            ;;
        --no-val)
            VAL_SEQS=()
            shift
            ;;
        --checkpoints)
            require_value "$1" "${2:-}"
            parse_list "$2" CHECKPOINT_NAMES
            shift 2
            ;;
        --epochs)
            require_value "$1" "${2:-}"
            parse_list "$2" EPOCHS
            shift 2
            ;;
        --exp)
            require_value "$1" "${2:-}"
            EXP="$2"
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
        --data-root)
            require_value "$1" "${2:-}"
            DATA_ROOT="$2"
            shift 2
            ;;
        --out-root)
            require_value "$1" "${2:-}"
            BATCH_OUT_ROOT="$2"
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
        --no-first-image-background)
            USE_FIRST_IMAGE_BACKGROUND=0
            shift
            ;;
        --use-first-image-background)
            USE_FIRST_IMAGE_BACKGROUND=1
            shift
            ;;
        --bbx-condition)
            RUN_BBX_CONDITION=1
            shift
            ;;
        --bbx-random-cases)
            require_value "$1" "${2:-}"
            BBX_RANDOM_CASES="$2"
            shift 2
            ;;
        --bbx-hands)
            require_value "$1" "${2:-}"
            BBX_HANDS="$2"
            shift 2
            ;;
        --bbx-json)
            require_value "$1" "${2:-}"
            BBX_JSON_FILES+=("$2")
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

if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "--parallel must be a positive integer, got: $MAX_PARALLEL" >&2
    exit 2
fi
if (( ${#TEST_SEQS[@]} == 0 && ${#TRAIN_SEQS[@]} == 0 && ${#VAL_SEQS[@]} == 0 )); then
    echo "No train, val, or test sequences selected." >&2
    exit 2
fi
if [[ -z "$DATA_ROOT" ]]; then
    DATA_ROOT="$PACKAGES_ROOT/$DATASET"
fi

RUN_DIR="$(find_run_dir)"

resolve_checkpoints "$RUN_DIR"
parse_list "$GPU_IDS" GPU_LIST
if (( ${#GPU_LIST[@]} == 0 )); then
    echo "No GPU ids selected." >&2
    exit 2
fi
if (( MAX_PARALLEL > ${#GPU_LIST[@]} )); then
    echo "Warning: parallel=$MAX_PARALLEL exceeds GPU count=${#GPU_LIST[@]}; jobs will share GPUs." >&2
fi

SPLITS=()
SEQS=()
for seq in "${TEST_SEQS[@]}"; do
    SPLITS+=("test")
    SEQS+=("$seq")
done
for seq in "${TRAIN_SEQS[@]}"; do
    SPLITS+=("train")
    SEQS+=("$seq")
done
for seq in "${VAL_SEQS[@]}"; do
    SPLITS+=("val")
    SEQS+=("$seq")
done

task_count=$(( ${#CHECKPOINT_PATHS[@]} * ${#SEQS[@]} ))
echo "Run: $RUN_NAME"
if [[ -n "$EXP" ]]; then
    echo "Experiment override: $EXP"
else
    echo "Experiment: auto from checkpoint resolved_config.yaml"
fi
echo "Dataset: $DATASET ($DATA_ROOT)"
echo "Checkpoints: ${#CHECKPOINT_PATHS[@]}"
echo "Sequences: ${#SEQS[@]}"
echo "Tasks: $task_count (parallel=$MAX_PARALLEL, GPUs=${GPU_LIST[*]})"

pending_pids=()
slot=0
for ckpt_path in "${CHECKPOINT_PATHS[@]}"; do
    for index in "${!SEQS[@]}"; do
        split="${SPLITS[$index]}"
        seq="${SEQS[$index]}"
        h5_path="$(resolve_seq_path "$split" "$seq")"
        if [[ ! -f "$h5_path" ]]; then
            echo "H5 file not found: $h5_path" >&2
            exit 1
        fi

        gpu_id="${GPU_LIST[$((slot % ${#GPU_LIST[@]}))]}"
        if (( MAX_PARALLEL == 1 )); then
            run_one "$gpu_id" "$ckpt_path" "$h5_path" "$split" "$seq"
        else
            run_one "$gpu_id" "$ckpt_path" "$h5_path" "$split" "$seq" &
            pending_pids+=("$!")
            if (( ${#pending_pids[@]} >= MAX_PARALLEL )); then
                wait_for_batch "${pending_pids[@]}"
                pending_pids=()
            fi
        fi
        slot=$((slot + 1))
    done
done

if (( ${#pending_pids[@]} > 0 )); then
    wait_for_batch "${pending_pids[@]}"
fi

echo "All evaluation tasks completed."
