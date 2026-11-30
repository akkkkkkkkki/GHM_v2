#!/usr/bin/env python3
"""Transfer source-sequence ARCTIC text into newly segmented staging H5 files."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

import h5py
import numpy as np


DEFAULT_OLD_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic"
)
DEFAULT_STAGE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/"
    "arctic_abs40_min60_20260807/ego/arctic"
)
COORD_RE = re.compile(r"<\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=DEFAULT_OLD_ROOT)
    parser.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def decode_strings(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def source_key(handle: h5py.File) -> tuple[str, str, int]:
    meta = handle["meta"].attrs
    return str(meta["subject"]), str(meta["sequence_name"]), int(meta["view_idx"])


def load_templates(root: Path) -> tuple[dict, dict]:
    exact = {}
    by_sequence = defaultdict(list)
    for path in sorted(root.glob("seq_*.h5")):
        with h5py.File(path, "r") as handle:
            key = source_key(handle)
            options = decode_strings(handle["text_options"][:])
            coord_states = decode_strings(handle["text_option_coord_state"][:])
            group_ids = np.asarray(handle["text_option_group_id"][:], dtype=np.int64)
            if not options or len(options) != len(coord_states) or len(options) != len(group_ids):
                raise ValueError(f"Invalid text options in {path}")
            record = {
                "path": path,
                "key": key,
                "options": options,
                "coord_states": coord_states,
                "group_ids": group_ids,
            }
            exact[key] = record
            by_sequence[key[1]].append(record)
    return exact, by_sequence


def retarget(options: list[str], coord_states: list[str], ratio: np.ndarray) -> list[str]:
    tag = f"<{float(ratio[0]):.4f},{float(ratio[1]):.4f}>"
    output = []
    for text, state in zip(options, coord_states):
        if state == "with_coord":
            if not COORD_RE.search(text):
                raise ValueError(f"with_coord option has no coordinate tag: {text!r}")
            text = COORD_RE.sub(tag, text)
        output.append(text)
    return output


def write_text(path: Path, template: dict, exact_match: bool, dry_run: bool) -> None:
    mode = "r" if dry_run else "r+"
    with h5py.File(path, mode) as handle:
        ratio = np.asarray(handle["object_coord_ratio"][:], dtype=np.float32)
        if ratio.shape != (2,) or not np.isfinite(ratio).all():
            raise ValueError(f"Invalid object_coord_ratio in {path}: {ratio}")
        options = retarget(template["options"], template["coord_states"], ratio)
        if dry_run:
            return
        for name in ("text_options", "text_option_coord_state", "text_option_group_id", "text_embeds"):
            if name in handle:
                del handle[name]
        string_dtype = h5py.string_dtype(encoding="utf-8")
        handle.create_dataset("text_options", data=np.asarray(options, dtype=object), dtype=string_dtype)
        handle.create_dataset(
            "text_option_coord_state",
            data=np.asarray(template["coord_states"], dtype=object),
            dtype=string_dtype,
        )
        handle.create_dataset("text_option_group_id", data=template["group_ids"])
        handle.attrs["caption"] = options[0]
        handle.attrs["has_text"] = True
        handle.attrs["text_annotation_source"] = (
            "arctic_staging_exact_source_coord_retarget_v1"
            if exact_match
            else "arctic_staging_sequence_template_coord_retarget_v1"
        )
        handle.attrs["text_annotation_template_file"] = str(template["path"])
        for name in ("text_embed_metadata", "text_embed_source"):
            if name in handle.attrs:
                del handle.attrs[name]


def main() -> int:
    args = parse_args()
    total = exact_count = fallback_count = 0
    train_exact, train_by_sequence = load_templates(args.old_root / "train")
    for split in args.splits:
        exact, by_sequence = load_templates(args.old_root / split)
        for path in sorted((args.stage_root / split).glob("seq_*.h5")):
            with h5py.File(path, "r") as handle:
                key = source_key(handle)
            template = exact.get(key)
            is_exact = template is not None
            if template is None:
                candidates = by_sequence.get(key[1]) or train_by_sequence.get(key[1])
                if not candidates:
                    raise KeyError(f"No text template for {path}: {key}")
                template = candidates[0]
            write_text(path, template, is_exact, args.dry_run)
            total += 1
            exact_count += int(is_exact)
            fallback_count += int(not is_exact)
    print(
        {"files": total, "exact": exact_count, "fallback": fallback_count, "dry_run": args.dry_run},
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
