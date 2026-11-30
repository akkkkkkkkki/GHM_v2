
#!/usr/bin/env bash

set -euo pipefail



# One-command HoloAssist comparison (zero-shot or HoloAssist-trained):

#   checkpoint -> shared HoloAssist contact staging -> GenHand + LatentAct

#   rollouts -> metrics -> best/median visualizations.



REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$REPO_ROOT/checkpoint_utils.sh"

GENMO_PYTHON="${GENMO_PYTHON:-/root/miniconda3/envs/genmo/bin/python}"



CHECKPOINT_PATH=""

RUN_NAME=""

CHECKPOINT_NAME=""

RUNS_ROOT=""



HOLOASSIST_ROOT="${HOLOASSIST_ROOT:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6/holoassist}"

LATENTACT_ROOT="${LATENTACT_ROOT:-/inspire/hdd/project/robot-dna/ky26130/latentact}"

LATENTACT_CHECKPOINT_DIR="${LATENTACT_CHECKPOINT_DIR:-$LATENTACT_ROOT/demo/model}"

LATENTACT_MANO_PATH="${LATENTACT_MANO_PATH:-$LATENTACT_ROOT/assets}"



# This list is audited against LatentAct's own tasks/test split and contact

# PKLs.  It is the legacy 12-sample pilot used when --selection is omitted.

SEQUENCES=(53 261 414 619 854 972 1363 3372 3383 3804 4194 4704)

SELECTION_SOURCE=""

FORCE_ZERO_NOISE=0



START_SEED=0

NUM_SEEDS=20

GPUS_CSV="0,1,2,3,4,5,6,7"

OUTPUT_ROOT=""

PREPARE_ONLY=0

DRY_RUN=0

ALLOW_HOLOASSIST_TRAINED=0

RUN_DETERMINISTIC=1
FAIR_LATENTACT=0

VISUALIZE=1

VISUALIZE_DEVICE=""

VISUALIZE_CONDITIONS=()

GUIDANCE_SCALE=""

CFG_STRICT_TEXT_UNCOND=""




usage() {

    cat <<'EOF'

Usage:

  bash run_holoassist_zeroshot_generation_metrics.sh --checkpoint PATH [options]



Runs contact-matched GenHand and LatentAct rollouts on a frozen HoloAssist

action-start subset, builds the shared manifest, evaluates best-of-K

geometric generation metrics, and renders best/median comparisons.



Options:

  --checkpoint PATH  GenHand .ckpt under RUN_DIR/checkpoints (required).

  --start-seed N     First rollout seed. Default: 0.

  --num-seeds N      Number of rollouts / best-of K. Default: 20.

  --gpus LIST        Physical GPU ids. Default: 0,1,2,3,4,5,6,7.

  --output-root DIR  Rollout, staging, and metric output directory.

                     Default is checkpoint-scoped under eval_out_generation_metrics.

  --selection PATH   Use a frozen action-start selection JSON instead of the

                     legacy 12-sample pilot. Build val/test selections with

                     script/build_holoassist_latentact_action_start.py.

  --fair-latentact   Enforce the paper-compatible matched common-subset protocol:
                     official LatentAct camera filter, tasks/val or tasks/test,
                     right hand, 30 native steps, exactly one rollout, and K=1.

  --force-zero-noise Use an all-zero GenHand diffusion input (deterministic K=1).

  --guidance-scale X Override GenHand CFG scale for every rollout.

  --cfg-strict-text-uncond
                     Clear text and coordinate presence flags in the GenHand
                     unconditional branch.

  --no-cfg-strict-text-uncond
                     Explicitly retain the checkpoint's non-strict behavior.

  --visualize-device DEVICE

                     MANO decode device for visualization. Defaults to the first physical GPU from --gpus. Use cpu for CPU-only.

  --visualize-conditions LIST

                     Optional comma-separated visualization subset. Default:

                     all selected conditions (legacy pilot prioritizes four).


  --skip-visualize   Stop after metrics/report generation.

  --prepare-only     Build contact-conditioned staging H5s, then stop.

  --dry-run          Build/reuse staging and print rollout commands only.
  --allow-holoassist-trained
                     Permit a checkpoint trained with HoloAssist. Required for
                     in-domain evaluation; the output is not labeled zero-shot.
  --skip-deterministic
                     Skip the additional deterministic LatentAct K=1 report.

  -h, --help         Show this help.



Completed artifacts are reused automatically.  The script has no interactive

confirmation and does not require pressing Enter.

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

        --checkpoint)

            require_value "$1" "${2:-}"

            CHECKPOINT_PATH="$2"

            shift 2

            ;;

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

        --selection)

            require_value "$1" "${2:-}"

            SELECTION_SOURCE="$2"

            shift 2

            ;;

        --force-zero-noise)

            FORCE_ZERO_NOISE=1

            shift

            ;;

        --fair-latentact)

            FAIR_LATENTACT=1

            shift

            ;;

        --guidance-scale)

            require_value "$1" "${2:-}"

            GUIDANCE_SCALE="$2"

            shift 2

            ;;

        --cfg-strict-text-uncond)

            CFG_STRICT_TEXT_UNCOND=1

            shift

            ;;

        --no-cfg-strict-text-uncond)

            CFG_STRICT_TEXT_UNCOND=0

            shift

            ;;

        --visualize-device)

            require_value "$1" "${2:-}"

            VISUALIZE_DEVICE="$2"

            shift 2

            ;;

        --visualize-conditions)

            require_value "$1" "${2:-}"

            conditions_value="${2//,/ }"

            read -r -a VISUALIZE_CONDITIONS <<< "$conditions_value"

            shift 2

            ;;



        --skip-visualize)

            VISUALIZE=0

            shift

            ;;

        --prepare-only)

            PREPARE_ONLY=1

            shift

            ;;

        --dry-run)

            DRY_RUN=1

            shift

            ;;

        --allow-holoassist-trained)

            ALLOW_HOLOASSIST_TRAINED=1

            shift

            ;;

        --skip-deterministic)

            RUN_DETERMINISTIC=0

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



if [[ -z "$CHECKPOINT_PATH" ]]; then

    echo "--checkpoint is required" >&2

    usage >&2

    exit 2

fi

if [[ ! -f "$CHECKPOINT_PATH" ]]; then

    echo "Checkpoint not found: $CHECKPOINT_PATH" >&2

    exit 1

fi

CHECKPOINT_DIR="$(cd "$(dirname "$CHECKPOINT_PATH")" && pwd)"

CHECKPOINT_PATH="$CHECKPOINT_DIR/$(basename "$CHECKPOINT_PATH")"

RUN_DIR="$(checkpoint_run_dir "$CHECKPOINT_PATH")"

CHECKPOINT_ROOT="$RUN_DIR/checkpoints"

RUN_NAME="$(basename "$RUN_DIR")"

CHECKPOINT_NAME="${CHECKPOINT_PATH#"$CHECKPOINT_ROOT"/}"

if [[ "$CHECKPOINT_NAME" == "$CHECKPOINT_PATH" ]]; then

    echo "--checkpoint must be inside RUN_DIR/checkpoints: $CHECKPOINT_PATH" >&2

    exit 2

fi

if [[ "$CHECKPOINT_NAME" != *.ckpt ]]; then

    echo "--checkpoint must end in .ckpt: $CHECKPOINT_PATH" >&2

    exit 2

fi

RUNS_ROOT="$(dirname "$RUN_DIR")"

RESOLVED_CONFIG="$RUN_DIR/resolved_config.yaml"



if [[ ! "$START_SEED" =~ ^[0-9]+$ ]]; then

    echo "--start-seed must be a non-negative integer; got: $START_SEED" >&2

    exit 2

fi

if [[ ! "$NUM_SEEDS" =~ ^[1-9][0-9]*$ ]]; then

    echo "--num-seeds must be a positive integer; got: $NUM_SEEDS" >&2

    exit 2

fi

if [[ "$FAIR_LATENTACT" == "1" ]]; then

    if [[ -z "$SELECTION_SOURCE" ]]; then

        echo "--fair-latentact requires --selection from the strict builder" >&2

        exit 2

    fi

    if [[ "$NUM_SEEDS" != "1" ]]; then

        echo "--fair-latentact requires --num-seeds 1 (no oracle best-of selection)" >&2

        exit 2

    fi

    if [[ "$FORCE_ZERO_NOISE" == "1" ]]; then

        echo "--fair-latentact does not allow GenHand-only --force-zero-noise" >&2

        exit 2

    fi

    RUN_DETERMINISTIC=0

fi



IFS=',' read -r -a GPU_IDS <<< "$GPUS_CSV"

if (( ${#GPU_IDS[@]} == 0 )); then

    echo "--gpus selected no devices" >&2

    exit 2

fi

for gpu_id in "${GPU_IDS[@]}"; do

    if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then

        echo "--gpus must contain non-negative integers; got: $GPUS_CSV" >&2

        exit 2

    fi

done

if [[ -z "$VISUALIZE_DEVICE" ]]; then

    VISUALIZE_DEVICE="cuda:${GPU_IDS[0]}"

fi



if [[ -z "$OUTPUT_ROOT" ]]; then

    checkpoint_label="$(checkpoint_label_from_path "$CHECKPOINT_PATH")"

    inference_suffix=""

    if [[ -n "$GUIDANCE_SCALE" ]]; then

        scale_label="${GUIDANCE_SCALE//./p}"

        inference_suffix="${inference_suffix}__cfg${scale_label}"

    fi

    if [[ "$CFG_STRICT_TEXT_UNCOND" == "1" ]]; then

        inference_suffix="${inference_suffix}__strictuncond"

    elif [[ "$CFG_STRICT_TEXT_UNCOND" == "0" ]]; then

        inference_suffix="${inference_suffix}__legacyuncond"

    fi

    OUTPUT_ROOT="$REPO_ROOT/eval_out_generation_metrics/${RUN_NAME}__${checkpoint_label}${inference_suffix}_holoassist_genhand_vs_latentact_bestof${NUM_SEEDS}"

fi

OUTPUT_ROOT="${OUTPUT_ROOT%/}"

if [[ -n "$SELECTION_SOURCE" ]]; then

    SELECTION_DIR="$(cd "$(dirname "$SELECTION_SOURCE")" && pwd)"

    SELECTION_JSON="$SELECTION_DIR/$(basename "$SELECTION_SOURCE")"

    if [[ ! -f "$SELECTION_JSON" ]]; then

        echo "Selection not found: $SELECTION_JSON" >&2

        exit 1

    fi

    STAGING_ROOT="$(

        "$GENMO_PYTHON" - "$SELECTION_JSON" "$FAIR_LATENTACT" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], "r", encoding="utf-8"))
strict = bool(int(sys.argv[2]))
if payload.get("dry_run"):
    raise SystemExit("Selection was emitted by --dry-run; rebuild without --dry-run")
if payload.get("window_steps") != 30:
    raise SystemExit("Selection must use a 30-step LatentAct window")
if "action-start" not in str(payload.get("window_sampling", "")):
    raise SystemExit("Selection is not an action-start protocol")
records = payload.get("records")
if not isinstance(records, list) or not records:
    raise SystemExit("Selection has no records")
if strict:
    if payload.get("require_latentact_official_camera_filter") is not True:
        raise SystemExit(
            "Fair mode requires a selection built with "
            "--require-latentact-official-camera-filter"
        )
    if payload.get("latentact_split") not in {"val", "test"}:
        raise SystemExit("Fair mode only accepts LatentAct tasks/val or tasks/test")
    failed = [
        record.get("condition_id", record.get("seq_id"))
        for record in records
        if record.get("latentact_official_cam_filter_pass") is not True
    ]
    if failed:
        raise SystemExit(f"Selection contains official-camera-filter failures: {failed}")
print(payload["staging_root"])
PY

    )"

    mapfile -t SEQUENCES < <(

        "$GENMO_PYTHON" - "$SELECTION_JSON" <<'PY'
import json
import sys

records = json.load(open(sys.argv[1], "r", encoding="utf-8"))["records"]
seq_ids = [int(record["seq_id"]) for record in records]
if len(seq_ids) != len(set(seq_ids)):
    raise SystemExit("Selection contains duplicate seq_id values")
for seq_id in seq_ids:
    print(seq_id)
PY

    )

else

    STAGING_ROOT="$OUTPUT_ROOT/staging/holoassist"

    SELECTION_JSON="$OUTPUT_ROOT/selection.json"

fi



for required_file in \
    "$GENMO_PYTHON" \
    "$CHECKPOINT_PATH" \
    "$RESOLVED_CONFIG" \
    "$REPO_ROOT/eval_oi2clip.sh" \
    "$REPO_ROOT/script/prepare_holoassist_latentact_staging.py" \
    "$REPO_ROOT/script/run_holoassist_latentact_rollout.py" \
    "$REPO_ROOT/script/recompute_h5_text_embeds.py" \
    "$REPO_ROOT/hand_eval/scripts/run_generation_metrics.py" \
    "$REPO_ROOT/hand_eval/scripts/visualize_existing_generation_rollouts.py" \
    "$LATENTACT_ROOT/demo_headless.py" \
    "$LATENTACT_CHECKPOINT_DIR/indexer.tar" \
    "$LATENTACT_CHECKPOINT_DIR/interpred.tar" \
    "$LATENTACT_CHECKPOINT_DIR/opt.txt" \
    "$LATENTACT_CHECKPOINT_DIR/ranges.pkl" \
    "$LATENTACT_MANO_PATH/MANO_RIGHT.pkl"; do

    if [[ ! -f "$required_file" ]]; then

        echo "Required file not found: $required_file" >&2

        exit 1

    fi

done



if grep -qi 'holoassist' "$RESOLVED_CONFIG" && [[ "$ALLOW_HOLOASSIST_TRAINED" != "1" ]]; then

    echo "Checkpoint config contains HoloAssist; pass --allow-holoassist-trained for in-domain evaluation." >&2

    exit 1

fi

if ! grep -Eq '^dataset_name:[[:space:]]*holo[[:space:]]*$' "$LATENTACT_CHECKPOINT_DIR/opt.txt"; then

    echo "LatentAct checkpoint is not the HoloAssist model: $LATENTACT_CHECKPOINT_DIR" >&2

    exit 1

fi



mkdir -p "$OUTPUT_ROOT"

CHECKPOINT_MARKER="$OUTPUT_ROOT/checkpoint_source.txt"

if [[ -f "$CHECKPOINT_MARKER" ]]; then

    IFS= read -r recorded_checkpoint < "$CHECKPOINT_MARKER" || true

    if [[ "$recorded_checkpoint" != "$CHECKPOINT_PATH" ]]; then

        echo "Output root belongs to another checkpoint: $recorded_checkpoint" >&2

        echo "Requested checkpoint: $CHECKPOINT_PATH" >&2

        echo "Choose a different --output-root." >&2

        exit 1

    fi

fi

printf '%s\n' "$CHECKPOINT_PATH" > "$CHECKPOINT_MARKER"

INFERENCE_MARKER="$OUTPUT_ROOT/genhand_inference_settings.txt"

requested_inference_settings="guidance_scale=${GUIDANCE_SCALE:-checkpoint};cfg_strict_text_uncond=${CFG_STRICT_TEXT_UNCOND:-checkpoint}"

if [[ -f "$INFERENCE_MARKER" ]]; then

    IFS= read -r recorded_inference_settings < "$INFERENCE_MARKER" || true

    if [[ "$recorded_inference_settings" != "$requested_inference_settings" ]]; then

        echo "Output root contains different GenHand inference settings: $recorded_inference_settings" >&2

        echo "Requested settings: $requested_inference_settings" >&2

        echo "Choose a different --output-root." >&2

        exit 1

    fi

fi

printf '%s\n' "$requested_inference_settings" > "$INFERENCE_MARKER"

cd "$REPO_ROOT"




echo "Checkpoint: $CHECKPOINT_PATH"

echo "Run:        $RUN_NAME"

echo "Output:     $OUTPUT_ROOT"

echo "CFG:        scale=${GUIDANCE_SCALE:-checkpoint} strict_text_uncond=${CFG_STRICT_TEXT_UNCOND:-checkpoint}"

if [[ "$FORCE_ZERO_NOISE" == "1" ]]; then

    echo "Noise:      zero (deterministic GenHand)"

else

    echo "Noise:      stochastic"

fi



echo "========== prepare shared HoloAssist contact conditions =========="

if [[ -z "$SELECTION_SOURCE" ]]; then

    "$GENMO_PYTHON" "$REPO_ROOT/script/prepare_holoassist_latentact_staging.py" \
        --source-root "$HOLOASSIST_ROOT" \
        --output-root "$STAGING_ROOT" \
        --selection-output "$SELECTION_JSON"

else

    echo "[selection] reuse frozen $(basename "$SELECTION_JSON") (${#SEQUENCES[@]} clips)"

fi



if [[ "$DRY_RUN" == "0" ]]; then

    if "$GENMO_PYTHON" - "$SELECTION_JSON" <<'PY'

import json

import sys



import h5py



selection = json.load(open(sys.argv[1], "r", encoding="utf-8"))

for record in selection["records"]:

    with h5py.File(record["h5"], "r") as handle:

        if bool(handle.attrs.get("text_embeds_stale", False)):

            raise SystemExit(1)

        if "text_embeds" not in handle or handle["text_embeds"].shape != (1, 77, 1024):

            raise SystemExit(1)

        options = [

            value.decode("utf-8") if isinstance(value, bytes) else str(value)

            for value in handle["text_options"][:]

        ]

        try:

            metadata = json.loads(str(handle.attrs["text_embed_metadata"]))

        except (KeyError, TypeError, json.JSONDecodeError):

            raise SystemExit(1)

        if metadata.get("source_texts") != options:

            raise SystemExit(1)

PY

    then

        echo "[text] reuse contact-conditioned T5 embeddings"

    else

        echo "[text] recompute contact-conditioned T5 embeddings on GPU ${GPU_IDS[0]}"

        CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" \
            "$GENMO_PYTHON" "$REPO_ROOT/script/recompute_h5_text_embeds.py" \
                --input "$STAGING_ROOT/val" \
                --write \
                --no-target-filter \
                --device cuda:0 \
                --batch-size "${#SEQUENCES[@]}"

    fi

else

    echo "[dry-run] skipping T5 recomputation"

fi



if [[ "$PREPARE_ONLY" == "1" ]]; then

    echo "Prepared staging: $STAGING_ROOT"

    echo "Selection:        $SELECTION_JSON"

    exit 0

fi



end_seed=$((START_SEED + NUM_SEEDS - 1))

for ((rollout_seed = START_SEED; rollout_seed <= end_seed; rollout_seed++)); do

    seed_root="$OUTPUT_ROOT/rollout_${rollout_seed}"

    genhand_root="$seed_root/genhand"

    latentact_root="$seed_root/latentact"

    missing_sequences=()



    for seq_id in "${SEQUENCES[@]}"; do

        artifact=""

        if [[ -d "$genhand_root" ]]; then

            artifact="$(

                find "$genhand_root" -type f \
                    -path "*/seq_${seq_id}/.work/generation/predict_output.pt" \
                    -print -quit

            )"

        fi

        if [[ "$DRY_RUN" == "0" && -n "$artifact" ]]; then

            echo "[GenHand] reuse seed=${rollout_seed} seq=${seq_id}"

        else

            missing_sequences+=("$seq_id")

        fi

    done



    if (( ${#missing_sequences[@]} > 0 )); then

        missing_csv="$(IFS=,; echo "${missing_sequences[*]}")"

        echo "========== seed ${rollout_seed}: GenHand (${#missing_sequences[@]} clips) =========="

        eval_args=(

            --run "$RUN_NAME"

            --dataset holoassist

            --data-root "$STAGING_ROOT"

            --no-test

            --no-train

            --val "$missing_csv"

            --runs-root "$RUNS_ROOT"

            --out-root "$genhand_root"

            --parallel "${#GPU_IDS[@]}"

            --gpus "$GPUS_CSV"

            --checkpoints "$CHECKPOINT_NAME"

            --no-first-image-background

        )

        if [[ "$DRY_RUN" == "1" ]]; then

            eval_args+=(--dry-run)

        fi

        PYTHON="$GENMO_PYTHON" \
        EVALUATE_TASKS=generation \
        EVAL_INFERENCE_SEED="$rollout_seed" \
        EVAL_FORCE_ZERO_NOISE="$FORCE_ZERO_NOISE" \
        EVAL_GUIDANCE_SCALE="$GUIDANCE_SCALE" \
        EVAL_CFG_STRICT_TEXT_UNCOND="$CFG_STRICT_TEXT_UNCOND" \
        EVAL_SKIP_RENDER=1 \
            bash "$REPO_ROOT/eval_oi2clip.sh" "${eval_args[@]}"

    else

        echo "[GenHand] seed=${rollout_seed}: all ${#SEQUENCES[@]} clips complete"

    fi



    echo "========== seed ${rollout_seed}: LatentAct =========="

    latentact_args=(

        --selection "$SELECTION_JSON"

        --output-dir "$latentact_root"

        --seed "$rollout_seed"

        --gpus "$GPUS_CSV"

        --parallel "${#GPU_IDS[@]}"

        --python "$GENMO_PYTHON"

        --latentact-root "$LATENTACT_ROOT"

        --checkpoint-dir "$LATENTACT_CHECKPOINT_DIR"

        --mano-path "$LATENTACT_MANO_PATH"

        --fps 5

    )

    # LatentAct's released eval.py uses argmax when stochastic=False.  Fair
    # K=1 evaluation must therefore be deterministic rather than drawing one
    # arbitrary Gumbel sample.
    if [[ "$FAIR_LATENTACT" == "1" ]]; then

        latentact_args+=(--deterministic)

    fi

    if [[ "$DRY_RUN" == "1" ]]; then

        latentact_args+=(--dry-run)

    fi

    "$GENMO_PYTHON" "$REPO_ROOT/script/run_holoassist_latentact_rollout.py" \
        "${latentact_args[@]}"



    if [[ "$DRY_RUN" == "0" ]]; then

        for seq_id in "${SEQUENCES[@]}"; do

            genhand_artifact="$(find "$genhand_root" -type f \
                -path "*/seq_${seq_id}/.work/generation/predict_output.pt" \
                -print -quit)"

            if [[ -z "$genhand_artifact" ]]; then

                echo "Missing GenHand prediction: seed=${rollout_seed} seq=${seq_id}" >&2

                exit 1

            fi

            if [[ ! -s "$latentact_root/seq_${seq_id}/predicted_motion.npy" ]]; then

                echo "Missing LatentAct prediction: seed=${rollout_seed} seq=${seq_id}" >&2

                exit 1

            fi

        done

    fi

done



DETERMINISTIC_LATENTACT_ROOT="$OUTPUT_ROOT/latentact_deterministic"

if [[ "$RUN_DETERMINISTIC" == "1" ]]; then

    echo "========== LatentAct deterministic K=1 =========="

    deterministic_args=(

        --selection "$SELECTION_JSON"

        --output-dir "$DETERMINISTIC_LATENTACT_ROOT"

        --seed "$START_SEED"

        --gpus "$GPUS_CSV"

        --parallel "${#GPU_IDS[@]}"

        --python "$GENMO_PYTHON"

        --latentact-root "$LATENTACT_ROOT"

        --checkpoint-dir "$LATENTACT_CHECKPOINT_DIR"

        --mano-path "$LATENTACT_MANO_PATH"

        --fps 5

        --deterministic

    )

    if [[ "$DRY_RUN" == "1" ]]; then

        deterministic_args+=(--dry-run)

    fi

    "$GENMO_PYTHON" "$REPO_ROOT/script/run_holoassist_latentact_rollout.py" \
        "${deterministic_args[@]}"

fi



if [[ "$DRY_RUN" == "1" ]]; then

    echo "Dry run complete; staging was prepared, but rollouts and metrics were skipped."

    exit 0

fi



echo "========== build manifest + evaluate =========="

metric_roots=()
metric_protocol_args=()

if [[ "$FAIR_LATENTACT" == "1" ]]; then

    metric_protocol_args+=(--latentact-paper-common)

fi

for ((rollout_seed = START_SEED; rollout_seed <= end_seed; rollout_seed++)); do

    metric_roots+=(

        --genhand-root "$OUTPUT_ROOT/rollout_${rollout_seed}/genhand"

        --latentact-root "$OUTPUT_ROOT/rollout_${rollout_seed}/latentact"

    )

done

"$GENMO_PYTHON" "$REPO_ROOT/hand_eval/scripts/run_generation_metrics.py" \
    "${metric_roots[@]}" \
    --output-dir "$OUTPUT_ROOT/metrics" \
    --best-of "$NUM_SEEDS" \
    --closest-frames 20 \
    --selection-metric trajectory_dtw_mm \
    --aggregate-hands right \
    --genhand-fps 30 \
    --latentact-fps 5 \
    --gt-fps 30 \
    --protocol latentact_30step \
    "${metric_protocol_args[@]}"



if [[ "$RUN_DETERMINISTIC" == "1" ]]; then

    echo "========== deterministic K=1 metrics =========="

    "$GENMO_PYTHON" "$REPO_ROOT/hand_eval/scripts/run_generation_metrics.py" \
        --genhand-root "$OUTPUT_ROOT/rollout_${START_SEED}/genhand" \
        --latentact-root "$DETERMINISTIC_LATENTACT_ROOT" \
        --output-dir "$OUTPUT_ROOT/metrics_deterministic_k1" \
        --best-of 1 \
        --closest-frames 20 \
        --selection-metric trajectory_dtw_mm \
        --aggregate-hands right \
        --genhand-fps 30 \
        --latentact-fps 5 \
        --gt-fps 30 \
        --protocol latentact_30step

fi



if [[ "$FAIR_LATENTACT" == "1" ]]; then

    echo "Protocol:   LatentAct paper-compatible matched common subset; K=1; no oracle selection"

else

    echo "Protocol:   LatentAct 30-step action start; same image/text/contact; no wrist condition"

fi

echo "Selection:  $SELECTION_JSON"

echo "Manifest:   $OUTPUT_ROOT/metrics/generation_manifest.json"

echo "Report:     $OUTPUT_ROOT/metrics/report.json"

echo "Markdown:   $OUTPUT_ROOT/metrics/summary.md"

if [[ "$RUN_DETERMINISTIC" == "1" ]]; then

    echo "K=1 report: $OUTPUT_ROOT/metrics_deterministic_k1/report.json"

fi



if [[ "$VISUALIZE" == "1" ]]; then

    echo "========== visualize existing best/median rollouts =========="

    visualize_args=(

        --manifest "$OUTPUT_ROOT/metrics/generation_manifest.json"

        --report "$OUTPUT_ROOT/metrics/report.json"

        --output-dir "$OUTPUT_ROOT/metrics/comparison_visualizations_aligned30"

        --best-of "$NUM_SEEDS"

        --mano-device "$VISUALIZE_DEVICE"

    )

    if [[ -n "${VISUALIZE_CONDITIONS[*]:-}" ]]; then

        visualize_args+=(--conditions "${VISUALIZE_CONDITIONS[@]}")

    fi

    "$GENMO_PYTHON" "$REPO_ROOT/hand_eval/scripts/visualize_existing_generation_rollouts.py" "${visualize_args[@]}"

    echo "Visuals:    $OUTPUT_ROOT/metrics/comparison_visualizations_aligned30"

fi
