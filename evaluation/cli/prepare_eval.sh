#!/usr/bin/env bash
# Source from Bash or Zsh so these exports apply to subsequent eval commands.
# Do not change the caller's working directory or shell options.

if { [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE[0]}" = "$0" ]; } ||
   { [ -n "${ZSH_VERSION:-}" ] && [ "${ZSH_EVAL_CONTEXT:-}" = toplevel ]; }; then
    printf 'Use: source ./prepare_eval.sh [CHECKPOINT_PATH]\n' >&2
    exit 2
fi

if [ "$#" -gt 1 ]; then
    printf 'Usage: source ./prepare_eval.sh [CHECKPOINT_PATH]\n' >&2
    return 2
fi
case "${1:-}" in
    -h|--help)
        printf '%s\n' \
            'Usage: source ./prepare_eval.sh [CHECKPOINT_PATH]' \
            'Exports PYTHON, CKPT, HOT3D_PACKAGE, HOT3D_INVISIBLE, HOT3D_YOLO.' \
            'Keeps existing nonempty values; a checkpoint argument overrides CKPT.' \
            'Default CKPT: 0905_xperience_no_show3d_env_scene_step_lr / recovery/step00140000.ckpt.'
        return 0
        ;;
esac

_genhand_eval_ckpt="${1:-${CKPT:-/inspire/hdd/global_user/ky26130/outputs/runs/0905_xperience_no_show3d_env_scene_step_lr_20260905_030619/checkpoints/recovery/step00140000.ckpt}}"
if [ ! -f "$_genhand_eval_ckpt" ]; then
    printf 'Checkpoint not found: %s\n' "$_genhand_eval_ckpt" >&2
    unset _genhand_eval_ckpt
    return 1
fi
# Keep a relative checkpoint usable even if the caller later changes directory.
_genhand_eval_ckpt="$(realpath "$_genhand_eval_ckpt")" || return 1

export PYTHON="${PYTHON:-/root/miniconda3/envs/genmo/bin/python}"
export CKPT="$_genhand_eval_ckpt"
export HOT3D_PACKAGE="${HOT3D_PACKAGE:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world}"
export HOT3D_INVISIBLE="${HOT3D_INVISIBLE:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d}"
export HOT3D_YOLO="${HOT3D_YOLO:-/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_yolo_h5_hot3d_gt_bipartite_reassigned_v2}"
unset _genhand_eval_ckpt

printf 'Eval environment ready.\nPYTHON=%s\nCKPT=%s\n' "$PYTHON" "$CKPT"
