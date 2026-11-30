#!/usr/bin/env bash

checkpoint_run_dir() {
    # Recovery checkpoints may be several levels below the training run.
    local path
    local directory
    local checkpoint_parent=""
    path="$(realpath -m "$1")"
    directory="$(dirname "$path")"
    while [[ "$directory" != / ]]; do
        if [[ -f "$directory/resolved_config.yaml" ]]; then
            printf '%s\n' "$directory"
            return
        fi
        if [[ "$(basename "$directory")" == checkpoints && -z "$checkpoint_parent" ]]; then
            checkpoint_parent="$(dirname "$directory")"
        fi
        directory="$(dirname "$directory")"
    done
    printf '%s\n' "${checkpoint_parent:-$(dirname "$path")}"
}

checkpoint_yaml_scalar() {
    local path="$1"
    local key="$2"
    [[ -f "$path" ]] || return 1
    awk -F': *' -v key="$key" '
        $1 ~ "^[[:space:]]*" key "$" {
            value = $2
            sub(/#.*/, "", value)
            gsub(/^[[:space:]]+/, "", value)
            gsub(/[[:space:]]+$/, "", value)
            if (value ~ /^".*"$/ || value ~ /^'\''.*'\''$/) {
                value = substr(value, 2, length(value) - 2)
            }
            print value
            exit
        }
    ' "$path"
}

resolve_checkpoint_dir() {
    local run_dir="$1"
    local config_path="$run_dir/resolved_config.yaml"
    local configured

    configured="$(checkpoint_yaml_scalar "$config_path" "checkpoint_dir" || true)"
    if [[ -n "$configured" && "$configured" != "null" && "$configured" != "~" ]]; then
        printf '%s\n' "$configured"
        return
    fi

    printf '%s\n' "$run_dir/checkpoints"
}

checkpoint_normalize_epoch() {
    local epoch="$1"
    if [[ ! "$epoch" =~ ^0*[0-9]+$ ]]; then
        echo "Invalid epoch: $epoch" >&2
        return 1
    fi
    printf '%d\n' "$((10#$epoch))"
}

checkpoint_epoch_from_name() {
    local name="$1"
    if [[ "$name" =~ (^|[^[:alnum:]_])epoch=?0*([0-9]+)([^0-9]|$) ]]; then
        printf '%d\n' "$((10#${BASH_REMATCH[2]}))"
        return
    fi
    return 1
}

checkpoint_label_from_path() {
    local path="$1"
    local name
    name="$(basename "$path")"
    if [[ "$name" =~ (^|[^[:alnum:]_])epoch=?([0-9]+)([^0-9]|$) ]]; then
        printf 'epoch%s\n' "${BASH_REMATCH[2]}"
        return
    fi
    printf '%s\n' "$(basename "$path" .ckpt)"
}

find_epoch_checkpoints() {
    local checkpoint_dir="$1"
    local epoch="$2"
    local target
    local path
    local parsed

    target="$(checkpoint_normalize_epoch "$epoch")" || return 1
    find "$checkpoint_dir" -type f -name '*.ckpt' 2>/dev/null | sort -V |
        while IFS= read -r path; do
            parsed="$(checkpoint_epoch_from_name "$(basename "$path")" || true)"
            if [[ -n "$parsed" && "$parsed" == "$target" ]]; then
                printf '%s\n' "$path"
            fi
        done
}

resolve_checkpoint_paths() {
    local run_dir="$1"
    local names_var="$2"
    local epochs_var="$3"
    local output_var="$4"
    local -n names_ref="$names_var"
    local -n epochs_ref="$epochs_var"
    local -n output_ref="$output_var"
    local checkpoint_dir
    local name
    local epoch
    local path
    local -a matches

    checkpoint_dir="$(resolve_checkpoint_dir "$run_dir")"
    if [[ ! -d "$checkpoint_dir" ]]; then
        echo "Checkpoint directory not found: $checkpoint_dir" >&2
        return 1
    fi

    output_ref=()
    if (( ${#names_ref[@]} > 0 )); then
        for name in "${names_ref[@]}"; do
            path="$checkpoint_dir/$name"
            if [[ ! -f "$path" ]]; then
                echo "Checkpoint not found: $path" >&2
                return 1
            fi
            output_ref+=("$path")
        done
    elif (( ${#epochs_ref[@]} > 0 )); then
        for epoch in "${epochs_ref[@]}"; do
            checkpoint_normalize_epoch "$epoch" >/dev/null || return 1
            mapfile -t matches < <(find_epoch_checkpoints "$checkpoint_dir" "$epoch")
            if (( ${#matches[@]} != 1 )); then
                echo "Expected one checkpoint for epoch $epoch, found ${#matches[@]} under $checkpoint_dir" >&2
                return 1
            fi
            output_ref+=("${matches[0]}")
        done
    else
        while IFS= read -r path; do
            output_ref+=("$path")
        done < <(find "$checkpoint_dir" -type f -name '*.ckpt' | sort -V)
    fi

    if (( ${#output_ref[@]} == 0 )); then
        echo "No checkpoints selected under $checkpoint_dir" >&2
        return 1
    fi
}
