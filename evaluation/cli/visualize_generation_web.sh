#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
INPUT_DIR=""
TASKS_CSV="auto"
SEQUENCES=""
OUT_ROOT=""
MAX_DISPLAY_POINTS="${WEB_MAX_DISPLAY_POINTS:-50000}"
SCENE_CROP_MARGIN="${WEB_SCENE_CROP_MARGIN:-0.25}"
EXCLUDE_GT_HAND_RADIUS_MM="${WEB_EXCLUDE_GT_HAND_RADIUS_MM:-8.0}"
FPS="${WEB_FPS:-30}"
MANO_ASSETS_ROOT="${MANO_ASSETS_ROOT:-$ROOT_DIR/assets/mano_v1_2}"
FORCE=1
SERVE=0
PORT=8000
BIND="0.0.0.0"
SEARCH_ROOT="${GENERATION_EVAL_ROOT:-/inspire/hdd/global_user/ky26130/outputs/eval_out_generation_samples}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage:
  bash visualize_generation_web.sh INPUT_DIR [options]
  bash visualize_generation_web.sh --input INPUT_DIR [options]

Build static Web viewers from existing generation prediction caches. INPUT_DIR
may be a checkpoint, an evaluation run, a seq_N directory, or a
.work/generation cache. A checkpoint is used to locate matching cached eval
roots below --search-root. No model inference or MP4 rendering is run.

Options:
  --tasks LIST              generation,generation_wrist, or auto. Default: auto,
                            which exports every task found below INPUT_DIR.
  --seq LIST                Optional comma/space-separated sequence ids.
  --out-root DIR            Viewer output root. Default: INPUT_DIR, or the seq_N
                            directory when INPUT_DIR is a task cache.
  --max-display-points N    Default: 50000.
  --scene-crop-margin M     Point-cloud crop margin in meters. Default: 0.25.
  --exclude-gt-hand-radius-mm MM
                            Remove frame-0 points close to the GT hand surface.
                            Default: 8.0; use 0 to disable.
  --fps VALUE               Web playback FPS. Default: 30.
  --mano-assets-root DIR    Default: assets/mano_v1_2.
  --search-root DIR         Find cached eval roots for checkpoint input below DIR.
                            Default: outputs/eval_out_generation_samples.
  --force                   Rebuild existing viewer data. This is the default.
  --reuse                   Reuse complete existing scene files.
  --serve                   Start an HTTP server after export (foreground).
  --port N                  HTTP port used by --serve. Default: 8000.
  --bind ADDRESS            HTTP bind address. Default: 0.0.0.0.
  --dry-run                 Print exporter commands without writing viewers.
  -h, --help

Examples:
  bash visualize_generation_web.sh /path/to/run__epoch24
  bash visualize_generation_web.sh /path/to/epoch24-loss.ckpt
  bash visualize_generation_web.sh /path/to/run__epoch24 --seq 1,57,213
  bash visualize_generation_web.sh /path/to/seq_213 --tasks generation --serve
EOF
}

require_value() {
    local option="$1"
    local value="${2:-}"
    [[ -n "$value" ]] || { echo "Missing value for $option" >&2; exit 2; }
}

quote_cmd() {
    local arg
    printf '  '
    for arg in "$@"; do
        printf '%q ' "$arg"
    done
    printf '\n'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input)
            require_value "$1" "${2:-}"
            INPUT_DIR="$2"
            shift 2
            ;;
        --tasks)
            require_value "$1" "${2:-}"
            TASKS_CSV="$2"
            shift 2
            ;;
        --seq)
            require_value "$1" "${2:-}"
            SEQUENCES="$2"
            shift 2
            ;;
        --out-root)
            require_value "$1" "${2:-}"
            OUT_ROOT="$2"
            shift 2
            ;;
        --max-display-points)
            require_value "$1" "${2:-}"
            MAX_DISPLAY_POINTS="$2"
            shift 2
            ;;
        --scene-crop-margin)
            require_value "$1" "${2:-}"
            SCENE_CROP_MARGIN="$2"
            shift 2
            ;;
        --exclude-gt-hand-radius-mm)
            require_value "$1" "${2:-}"
            EXCLUDE_GT_HAND_RADIUS_MM="$2"
            shift 2
            ;;
        --fps)
            require_value "$1" "${2:-}"
            FPS="$2"
            shift 2
            ;;
        --mano-assets-root)
            require_value "$1" "${2:-}"
            MANO_ASSETS_ROOT="$2"
            shift 2
            ;;
        --search-root)
            require_value "$1" "${2:-}"
            SEARCH_ROOT="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --reuse)
            FORCE=0
            shift
            ;;
        --serve)
            SERVE=1
            shift
            ;;
        --port)
            require_value "$1" "${2:-}"
            PORT="$2"
            shift 2
            ;;
        --bind)
            require_value "$1" "${2:-}"
            BIND="$2"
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
        --*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ -n "$INPUT_DIR" ]]; then
                echo "Only one INPUT_DIR may be provided" >&2
                exit 2
            fi
            INPUT_DIR="$1"
            shift
            ;;
    esac
done

[[ -n "$INPUT_DIR" ]] || { echo "INPUT_DIR is required" >&2; usage >&2; exit 2; }
[[ "$MAX_DISPLAY_POINTS" =~ ^[1-9][0-9]*$ ]] \
    || { echo "--max-display-points must be positive" >&2; exit 2; }
[[ "$PORT" =~ ^[1-9][0-9]*$ ]] && (( PORT <= 65535 )) \
    || { echo "--port must be between 1 and 65535" >&2; exit 2; }
awk -v value="$FPS" 'BEGIN { exit !(value + 0 > 0) }' \
    || { echo "--fps must be > 0" >&2; exit 2; }
awk -v value="$EXCLUDE_GT_HAND_RADIUS_MM" 'BEGIN { exit !(value + 0 >= 0) }' \
    || { echo "--exclude-gt-hand-radius-mm must be >= 0" >&2; exit 2; }

[[ -d "$MANO_ASSETS_ROOT" ]] \
    || { echo "MANO assets root not found: $MANO_ASSETS_ROOT" >&2; exit 1; }
MANO_ASSETS_ROOT="$(realpath "$MANO_ASSETS_ROOT")"
SEQUENCES="${SEQUENCES// /,}"

if [[ -f "$INPUT_DIR" && "$INPUT_DIR" == *.ckpt ]]; then
    CHECKPOINT_PATH="$(realpath "$INPUT_DIR")"
    [[ -d "$SEARCH_ROOT" ]] \
        || { echo "Checkpoint search root not found: $SEARCH_ROOT" >&2; exit 1; }
    SEARCH_ROOT="$(realpath "$SEARCH_ROOT")"
    [[ -z "$OUT_ROOT" ]] || {
        echo "--out-root is not supported with checkpoint input; each viewer is written beside its cache" >&2
        exit 2
    }
    [[ -z "$SEQUENCES" ]] || {
        echo "--seq is ambiguous across checkpoint datasets; pass one matched eval root as INPUT_DIR" >&2
        exit 2
    }
    mapfile -t MATCHED_EVAL_ROOTS < <(
        "$PYTHON_BIN" - "$CHECKPOINT_PATH" "$SEARCH_ROOT" <<'PY'
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1]).resolve()
search_root = Path(sys.argv[2]).resolve()
matched = set()
for manifest in search_root.rglob('manifest.json'):
    try:
        payload = json.loads(manifest.read_text(encoding='utf-8'))
        saved_checkpoint = payload.get('ckpt_path')
        if not saved_checkpoint or Path(saved_checkpoint).expanduser().resolve() != checkpoint:
            continue
        eval_root = manifest.parent.parent
        if any(
            (manifest.parent / '.work' / task / 'sample.pt').is_file()
            and (manifest.parent / '.work' / task / 'predict_output.pt').is_file()
            for task in ('generation', 'generation_wrist')
        ):
            matched.add(eval_root.resolve())
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        continue
for path in sorted(matched, key=str):
    print(path)
PY
    )
    if (( ${#MATCHED_EVAL_ROOTS[@]} == 0 )); then
        echo "No cached generation evaluation found for checkpoint:" >&2
        echo "  $CHECKPOINT_PATH" >&2
        echo "below:" >&2
        echo "  $SEARCH_ROOT" >&2
        echo "Run visualize_generation_samples.sh first, or pass an existing eval root." >&2
        exit 1
    fi

    echo "Found ${#MATCHED_EVAL_ROOTS[@]} cached eval roots for $(basename "$CHECKPOINT_PATH"):"
    printf '  %s\n' "${MATCHED_EVAL_ROOTS[@]}"
    for eval_root in "${MATCHED_EVAL_ROOTS[@]}"; do
        child_cmd=(
            bash "$ROOT_DIR/visualize_generation_web.sh"
            "$eval_root"
            --tasks "$TASKS_CSV"
            --max-display-points "$MAX_DISPLAY_POINTS"
            --scene-crop-margin "$SCENE_CROP_MARGIN"
            --exclude-gt-hand-radius-mm "$EXCLUDE_GT_HAND_RADIUS_MM"
            --fps "$FPS"
            --mano-assets-root "$MANO_ASSETS_ROOT"
        )
        if [[ "$FORCE" == "1" ]]; then
            child_cmd+=(--force)
        else
            child_cmd+=(--reuse)
        fi
        if [[ "$DRY_RUN" == "1" ]]; then
            child_cmd+=(--dry-run)
        fi
        echo
        echo "Cached eval root: $eval_root"
        "${child_cmd[@]}"
    done
    if [[ "$SERVE" == "1" && "$DRY_RUN" == "0" ]]; then
        echo "Serving $SEARCH_ROOT at http://localhost:$PORT/"
        exec "$PYTHON_BIN" -m http.server "$PORT" --bind "$BIND" --directory "$SEARCH_ROOT"
    fi
    echo
    echo "All checkpoint-matched viewers exported. Serve them with:"
    printf '  %q -m http.server %q --bind %q --directory %q\n' \
        "$PYTHON_BIN" "$PORT" "$BIND" "$SEARCH_ROOT"
    exit 0
fi

if [[ ! -d "$INPUT_DIR" && "$DRY_RUN" == "0" ]]; then
    echo "Input must be a checkpoint file or cache directory; not found: $INPUT_DIR" >&2
    exit 1
fi
INPUT_DIR="$(realpath -m "$INPUT_DIR")"
if [[ -z "$OUT_ROOT" ]]; then
    if [[ "$(basename "$(dirname "$INPUT_DIR")")" == ".work" \
          && ( "$(basename "$INPUT_DIR")" == "generation" \
               || "$(basename "$INPUT_DIR")" == "generation_wrist" ) ]]; then
        OUT_ROOT="$(dirname "$(dirname "$INPUT_DIR")")"
    else
        OUT_ROOT="$INPUT_DIR"
    fi
else
    OUT_ROOT="$(realpath -m "$OUT_ROOT")"
fi

has_task_cache() {
    local task="$1"
    local sample
    if [[ "$(basename "$INPUT_DIR")" == "$task" \
          && -f "$INPUT_DIR/sample.pt" \
          && -f "$INPUT_DIR/predict_output.pt" ]]; then
        return 0
    fi
    if [[ -f "$INPUT_DIR/.work/$task/sample.pt" \
          && -f "$INPUT_DIR/.work/$task/predict_output.pt" ]]; then
        return 0
    fi
    while IFS= read -r sample; do
        if [[ -f "$(dirname "$sample")/predict_output.pt" ]]; then
            return 0
        fi
    done < <(find "$INPUT_DIR" -type f -path "*/.work/$task/sample.pt" -print)
    return 1
}

TASKS=()
if [[ "$TASKS_CSV" == "auto" ]]; then
    [[ -d "$INPUT_DIR" ]] \
        || { echo "--tasks auto requires an existing INPUT_DIR" >&2; exit 1; }
    for task in generation generation_wrist; do
        if has_task_cache "$task"; then
            TASKS+=("$task")
        fi
    done
else
    normalized_tasks="${TASKS_CSV//,/ }"
    for task in $normalized_tasks; do
        case "$task" in
            generation|generation_wrist)
                TASKS+=("$task")
                ;;
            *)
                echo "--tasks must contain generation, generation_wrist, or auto; got: $task" >&2
                exit 2
                ;;
        esac
    done
fi
(( ${#TASKS[@]} > 0 )) \
    || { echo "No complete generation cache found below: $INPUT_DIR" >&2; exit 1; }

VIEWER_INDEXES=()
for task in "${TASKS[@]}"; do
    if [[ "$DRY_RUN" == "0" ]] && ! has_task_cache "$task"; then
        echo "No complete $task cache found below: $INPUT_DIR" >&2
        exit 1
    fi
    out_dir="$OUT_ROOT/${task}_contact_viewer"
    cmd=(
        "$PYTHON_BIN" script/export_generation_contact_viewer.py
        "$INPUT_DIR"
        --task "$task"
        --out-dir "$out_dir"
        --max-display-points "$MAX_DISPLAY_POINTS"
        --scene-crop-margin "$SCENE_CROP_MARGIN"
        --exclude-gt-hand-radius-mm "$EXCLUDE_GT_HAND_RADIUS_MM"
        --fps "$FPS"
        --mano-assets-root "$MANO_ASSETS_ROOT"
    )
    if [[ -n "$SEQUENCES" ]]; then
        cmd+=(--seq "$SEQUENCES")
    fi
    if [[ "$FORCE" == "1" ]]; then
        cmd+=(--force)
    fi

    echo "Exporting $task from existing prediction caches:"
    quote_cmd "${cmd[@]}"
    if [[ "$DRY_RUN" == "0" ]]; then
        "${cmd[@]}"
    fi
    VIEWER_INDEXES+=("$out_dir/index.html")
done

echo
echo "Web viewers:"
printf '  %s\n' "${VIEWER_INDEXES[@]}"
if [[ "$SERVE" == "1" && "$DRY_RUN" == "0" ]]; then
    echo "Serving $OUT_ROOT at http://localhost:$PORT/"
    exec "$PYTHON_BIN" -m http.server "$PORT" --bind "$BIND" --directory "$OUT_ROOT"
fi
echo "Serve them with:"
printf '  %q -m http.server %q --bind %q --directory %q\n' \
    "$PYTHON_BIN" "$PORT" "$BIND" "$OUT_ROOT"
