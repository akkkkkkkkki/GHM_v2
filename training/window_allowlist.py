"""Restrict a training split after scene validation and before sampler construction."""
import json
from pathlib import Path


def filter_training_windows(dataset, source: str, path: Path) -> None:
    info = json.loads(path.read_text())
    if (info["source"], info["window_size"], info["stride"]) != (
        source, dataset.window_size, dataset.stride
    ):
        raise ValueError(f"Window manifest mismatch for {source}: {path}")
    requested = {tuple(row) for row in info["windows"]}
    if not requested or len(requested) != len(info["windows"]):
        raise ValueError(f"Empty or duplicate windows in {path}")
    stems = [Path(f).stem for f in dataset.files]
    selected = []
    seen = set()
    for win in dataset.windows:
        key = (stems[win.file_index], win.start, win.end, win.source_length)
        if key in requested:
            selected.append(win)
            seen.add(key)
    if seen != requested or len(selected) != len(requested):
        raise ValueError(f"{source}: expected {len(requested)} unique windows, "
                         f"matched {len(seen)} unique, {len(selected)} total")
    print(f"[window-allowlist] {source}: kept {len(selected)}/{len(dataset.windows)}", flush=True)
    dataset.windows = selected
    dataset._cached_sequence_lengths = [w.end - w.start for w in selected]
