#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
EXP_NAME="${EXP:-full_big_mainline}"

exec "$PYTHON_BIN" -u -m script.train_minimal \
  --exp "$EXP_NAME" \
  --seed "${TRAIN_SEED:-42}" \
  --no-load-llm \
  --devices 1 \
  --batch-size "${BATCH_SIZE:-4}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --bucket-size 0 \
  --batching-mode sequence \
  --max-epochs 1 \
  --limit-train-batches 2 \
  --limit-val-batches 0 \
  --logger none \
  "$@"
