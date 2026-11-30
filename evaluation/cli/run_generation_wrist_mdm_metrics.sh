#!/usr/bin/env bash
set -euo pipefail

GEN_REPO="/inspire/hdd/global_user/ky26130/gen_hand"
GEN_RUN="mix50_direct_mano0_show3d_hot3d_left_refit_8gpu_halfbatch_20260805_023539"
GEN_CKPT="epoch179-val_loss_total502.7461.ckpt"
RUNS_ROOT="/inspire/hdd/global_user/ky26130/outputs/runs"

MDM_REPO="/inspire/hdd/global_user/ky26130/motion-diffusion-model"
MDM_CKPT="$MDM_REPO/checkpoints/hand_mdm_ego_2gpu/model_final.pt"

DATA_ROOT="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego"
OUTPUT_ROOT=""
START_SEED=0
NUM_SEEDS=20
GPUS_CSV="0,1,2,3,4,5,6,7"
DRY_RUN=0

SEQUENCES=(5 8 9 12 14 24 25 26 28 29 31 33)

usage() {
    cat <<'EOF'
Usage:
  bash run_generation_wrist_mdm_metrics.sh [options]

Runs the oracle-wrist comparison end to end:
  1. GenHand generation_wrist rollouts.
  2. GT-wrist-conditioned Hand-MDM rollouts on the same ARCTIC H5 files.
  3. Manifest construction and geometric metric evaluation.

Options:
  --start-seed N     First rollout seed. Default: 0.
  --num-seeds N      Number of rollout seeds and best-of K. Default: 20.
  --gpus LIST        Comma-separated physical GPU ids. Default: 0,1,2,3,4,5,6,7.
  --output-root DIR  Rollout and metric output directory.
  --dry-run          Print/validate rollout commands without model inference or writes.
  -h, --help         Show this help.

Completed prediction artifacts are reused on rerun. No interactive confirmation
is required.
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

while [[ $# -gt 0 ]]; do
    case "$1" in
        --start-seed)
            require_value "$1" "${2:-}"
            START_SEED="$2"
            shift 2
            ;;
        --num-seeds)
            require_value "$1" "${2:-}"
            NUM_SEEDS="$2"
            shift 2
            ;;
        --gpus)
            require_value "$1" "${2:-}"
            GPUS_CSV="$2"
            shift 2
            ;;
        --output-root)
            require_value "$1" "${2:-}"
            OUTPUT_ROOT="$2"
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

if [[ ! "$START_SEED" =~ ^[0-9]+$ ]]; then
    echo "--start-seed must be a non-negative integer; got: $START_SEED" >&2
    exit 2
fi
if [[ ! "$NUM_SEEDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--num-seeds must be a positive integer; got: $NUM_SEEDS" >&2
    exit 2
fi

IFS=',' read -r -a GPU_IDS <<< "$GPUS_CSV"
if (( ${#GPU_IDS[@]} == 0 )); then
    echo "--gpus selected no devices" >&2
    exit 2
fi
for gpu_id in "${GPU_IDS[@]}"; do
    if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
        echo "--gpus must contain comma-separated non-negative integers; got: $GPUS_CSV" >&2
        exit 2
    fi
done

if [[ -z "$OUTPUT_ROOT" ]]; then
    OUTPUT_ROOT="$GEN_REPO/eval_out_generation_metrics/epoch179_genhand_wrist_vs_mdm_wrist_bestof${NUM_SEEDS}"
fi
OUTPUT_ROOT="${OUTPUT_ROOT%/}"

GEN_CKPT_PATH="$RUNS_ROOT/$GEN_RUN/checkpoints/$GEN_CKPT"
for required_file in \
    "$GEN_CKPT_PATH" \
    "$MDM_CKPT" \
    "$GEN_REPO/eval_oi2clip.sh" \
    "$GEN_REPO/hand_eval/scripts/run_generation_metrics.py" \
    "$MDM_REPO/sample/sample_hand_mdm.py"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
for seq_id in "${SEQUENCES[@]}"; do
    h5_path="$DATA_ROOT/arctic/test/seq_${seq_id}.h5"
    if [[ ! -f "$h5_path" ]]; then
        echo "Required H5 not found: $h5_path" >&2
        exit 1
    fi
done
if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found" >&2
    exit 1
fi

wait_for_jobs() {
    local failed=0
    local pid
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$OUTPUT_ROOT"
fi

end_seed=$((START_SEED + NUM_SEEDS - 1))
for ((rollout_seed = START_SEED; rollout_seed <= end_seed; rollout_seed++)); do
    seed_root="$OUTPUT_ROOT/rollout_${rollout_seed}"
    genhand_root="$seed_root/genhand"

    echo "========== seed ${rollout_seed}: GenHand generation_wrist =========="
    genhand_count=0
    if [[ -d "$genhand_root" ]]; then
        genhand_count="$(find "$genhand_root" -type f -name predict_output.pt | wc -l | tr -d ' ')"
    fi
    if [[ "$DRY_RUN" == "0" && "$genhand_count" -eq "${#SEQUENCES[@]}" ]]; then
        echo "[GenHand] reuse $genhand_count completed artifacts"
    else
        genhand_args=(
            --run "$GEN_RUN"
            --dataset arctic
            --data-root "$DATA_ROOT/arctic"
            --no-train
            --no-val
            --test 5,8,9,12,14,24,25,26,28,29,31,33
            --runs-root "$RUNS_ROOT"
            --out-root "$genhand_root"
            --parallel "${#GPU_IDS[@]}"
            --gpus "$GPUS_CSV"
            --checkpoints "$GEN_CKPT"
            --no-first-image-background
        )
        if [[ "$DRY_RUN" == "1" ]]; then
            genhand_args+=(--dry-run)
        fi
        EVALUATE_TASKS=generation_wrist \
        EVAL_INFERENCE_SEED="$rollout_seed" \
        EVAL_SKIP_RENDER=1 \
            bash "$GEN_REPO/eval_oi2clip.sh" "${genhand_args[@]}"
    fi

    echo "========== seed ${rollout_seed}: Hand-MDM oracle wrist =========="
    mdm_root="$seed_root/mdm"
    mdm_log_root="$seed_root/logs/mdm"
    if [[ "$DRY_RUN" == "0" ]]; then
        mkdir -p "$mdm_root" "$mdm_log_root"
    fi
    pids=()
    dry_run_slot=0

    for seq_id in "${SEQUENCES[@]}"; do
        output_dir="$mdm_root/seq_${seq_id}"
        output_file="$output_dir/mano_prediction_and_gt.pt"
        log_file="$mdm_log_root/seq_${seq_id}.log"

        if [[ "$DRY_RUN" == "0" && -f "$output_file" ]]; then
            echo "[MDM] reuse seed=${rollout_seed} seq=${seq_id}"
            continue
        fi

        if [[ "$DRY_RUN" == "1" ]]; then
            gpu_id="${GPU_IDS[$((dry_run_slot % ${#GPU_IDS[@]}))]}"
            dry_run_slot=$((dry_run_slot + 1))
            echo "[dry-run MDM] seed=${rollout_seed} seq=${seq_id} gpu=${gpu_id} output=${output_file}"
        else
            gpu_id="${GPU_IDS[${#pids[@]}]}"
            mkdir -p "$output_dir"
            echo "[MDM] seed=${rollout_seed} seq=${seq_id} gpu=${gpu_id}"
            (
                cd "$MDM_REPO"
                CUDA_VISIBLE_DEVICES="$gpu_id" \
                    conda run --no-capture-output -n genmo \
                    python -m sample.sample_hand_mdm \
                    --checkpoint "$MDM_CKPT" \
                    --h5-path "$DATA_ROOT/arctic/test/seq_${seq_id}.h5" \
                    --data-root "$DATA_ROOT" \
                    --dataset arctic \
                    --split test \
                    --guidance-scale 2.5 \
                    --seed "$rollout_seed" \
                    --total-frames 0 \
                    --device cuda \
                    --output "$output_file"
            ) >"$log_file" 2>&1 &
            pids+=("$!")
        fi

        if (( ${#pids[@]} == ${#GPU_IDS[@]} )); then
            if ! wait_for_jobs "${pids[@]}"; then
                echo "MDM rollout failed; inspect $mdm_log_root" >&2
                exit 1
            fi
            pids=()
        fi
    done

    if (( ${#pids[@]} > 0 )); then
        if ! wait_for_jobs "${pids[@]}"; then
            echo "MDM rollout failed; inspect $mdm_log_root" >&2
            exit 1
        fi
    fi
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dry run complete; no inference, output, or metric evaluation was written."
    exit 0
fi

echo "========== build manifest + evaluate =========="
conda run --no-capture-output -n genmo \
    python "$GEN_REPO/hand_eval/scripts/run_generation_metrics.py" \
    --genhand-root "$OUTPUT_ROOT" \
    --mdm-root "$OUTPUT_ROOT" \
    --output-dir "$OUTPUT_ROOT/metrics" \
    --best-of "$NUM_SEEDS" \
    --closest-frames 20 \
    --aggregate-hands both

echo "Metrics: $OUTPUT_ROOT/metrics"
