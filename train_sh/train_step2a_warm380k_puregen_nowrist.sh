#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP_NAME="${EXP_NAME:-pilot_step2a_warm380k_puregen_nowrist}"
export RUN_NAME="${RUN_NAME:-step2a_warm380k_puregen_nowrist_50k_seed42}"
export MAX_STEPS="${MAX_STEPS:-50000}"
export MASTER_PORT="${MASTER_PORT:-29627}"
exec bash "$ROOT_DIR/train_sh/train_pilot_step2_interleaved.sh" --route a --warm-start-380k "$@"
