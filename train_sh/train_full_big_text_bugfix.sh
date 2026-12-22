#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXP_NAME="${EXP_NAME:-full_big_text_bugfix}"
export MAX_STEPS="${MAX_STEPS:-380000}"
exec bash "$ROOT_DIR/train_sh/train_pilot_clean_text_bugfix.sh" "$@"
