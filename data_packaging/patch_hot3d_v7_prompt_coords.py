#!/usr/bin/env python3
"""Patch HOT3D v7 prompt coordinates for the preprocessed cw90 image frame.

The packaged HOT3D images are rotated clockwise by 90 degrees, while the
stored prompt coordinates were projected in the unrotated image frame.  This
tool rewrites only coordinate-bearing ``text_options`` using
``(x, y) -> (1 - y, x)``.  Coordinates outside the normalized image are
removed.  If that leaves an option without coordinates, its existing
``without_coord`` partner is kept instead.

The default mode is read-only.  Writing to a separate output root clones each
HDF5 file before patching it.  ``--in-place`` is available but deliberately
explicit; each file is still patched through a temporary clone and atomically
replaced.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v7/hot3d"
)
PATCH_SCHEMA = "hot3d_v7_prompt_coord_cw90_v1"
FICLONE = 0x40049409
WITH_COORD = "with_coord"
WITHOUT_COORD = "without_coord"
COORD_RE = re.compile(
    r"<\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*>"
)


@dataclass
class RewriteStats:
    coords_seen: int = 0
    coords_kept: int = 0
    coords_dropped: int = 0
    options_changed: int = 0
    options_dropped: int = 0

    def add(self, other: "RewriteStats") -> None:
        for key in asdict(self):
            setattr(self, key, getattr(self, key) + getattr(other, key))


def decode_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return decode_text(value.item())
    return str(value)


def read_text_dataset(h5_file: h5py.File, name: str) -> list[str]:
    if name not in h5_file or not isinstance(h5_file[name], h5py.Dataset):
        return []
    value = h5_file[name][()]
    if isinstance(value, np.ndarray):
        return [decode_text(item) for item in value.reshape(-1)]
    return [decode_text(value)]


def rewrite_coord_text(text: str, precision: int) -> tuple[str, RewriteStats]:
    stats = RewriteStats()

    def replace(match: re.Match[str]) -> str:
        stats.coords_seen += 1
        x_old = float(match.group(1))
        y_old = float(match.group(2))
        x_new = 1.0 - y_old
        y_new = x_old
        if not (
            math.isfinite(x_new)
            and math.isfinite(y_new)
            and 0.0 <= x_new <= 1.0
            and 0.0 <= y_new <= 1.0
        ):
            stats.coords_dropped += 1
            return ""
        stats.coords_kept += 1
        return f"<{x_new:.{precision}f},{y_new:.{precision}f}>"

    rewritten = COORD_RE.sub(replace, text)
    if rewritten != text:
        stats.options_changed = 1
    return rewritten, stats


def rewrite_options(
    texts: list[str],
    states: list[str],
    group_ids: list[int],
    *,
    precision: int,
) -> tuple[list[str], list[str], list[int], RewriteStats]:
    if not (len(texts) == len(states) == len(group_ids)):
        raise ValueError(
            "text_options, text_option_coord_state and text_option_group_id "
            "must have the same length"
        )

    coordless_groups = {
        group_id
        for state, group_id in zip(states, group_ids)
        if state == WITHOUT_COORD
    }
    output_texts: list[str] = []
    output_states: list[str] = []
    output_groups: list[int] = []
    total = RewriteStats()

    for text, state, group_id in zip(texts, states, group_ids):
        if state != WITH_COORD:
            output_texts.append(text)
            output_states.append(state)
            output_groups.append(group_id)
            continue

        rewritten, stats = rewrite_coord_text(text, precision)
        total.add(stats)
        remaining = len(COORD_RE.findall(rewritten))
        if stats.coords_seen and remaining == 0 and group_id in coordless_groups:
            total.options_dropped += 1
            continue
        if stats.coords_seen and remaining == 0:
            state = WITHOUT_COORD
        output_texts.append(rewritten)
        output_states.append(state)
        output_groups.append(group_id)

    return output_texts, output_states, output_groups, total


def replace_dataset(h5_file: h5py.File, name: str, values: list[Any]) -> None:
    if name in h5_file:
        del h5_file[name]
    if name in {"text_options", "text_option_coord_state"}:
        dtype = h5py.string_dtype(encoding="utf-8")
        h5_file.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)
    else:
        h5_file.create_dataset(name, data=np.asarray(values, dtype=np.int64))


def patch_open_file(h5_file: h5py.File, *, precision: int) -> RewriteStats:
    if h5_file.attrs.get("hot3d_prompt_coord_patch_schema") == PATCH_SCHEMA:
        return RewriteStats()
    texts = read_text_dataset(h5_file, "text_options")
    states = read_text_dataset(h5_file, "text_option_coord_state")
    if "text_option_group_id" not in h5_file:
        raise ValueError("missing text_option_group_id")
    group_ids = [int(value) for value in np.asarray(h5_file["text_option_group_id"]).reshape(-1)]
    if not texts:
        return RewriteStats()

    new_texts, new_states, new_groups, stats = rewrite_options(
        texts, states, group_ids, precision=precision
    )
    if not stats.options_changed:
        return stats

    replace_dataset(h5_file, "text_options", new_texts)
    replace_dataset(h5_file, "text_option_coord_state", new_states)
    replace_dataset(h5_file, "text_option_group_id", new_groups)

    # Never leave embeddings that silently correspond to the old prompt text.
    if "text_embeds" in h5_file:
        del h5_file["text_embeds"]
    h5_file.attrs["text_embeds_stale"] = True
    h5_file.attrs["hot3d_prompt_coord_patch_schema"] = PATCH_SCHEMA
    h5_file.attrs["hot3d_prompt_coord_patch_formula"] = "x_new=1-y_old,y_new=x_old"
    h5_file.attrs["hot3d_prompt_coord_patch_generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()
    h5_file.attrs["hot3d_prompt_coord_patch_stats"] = json.dumps(asdict(stats))
    return stats


def clone_or_copy(
    source: Path,
    target: Path,
    *,
    clone_mode: str = "auto",
    require_reflink: bool = False,
) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if clone_mode == "copy":
        shutil.copy2(source, target)
        return "copy"
    try:
        with source.open("rb") as source_file, target.open("wb") as target_file:
            fcntl.ioctl(target_file.fileno(), FICLONE, source_file.fileno())
        shutil.copystat(source, target)
        return "reflink"
    except OSError:
        if target.exists():
            target.unlink()
        if require_reflink or clone_mode == "reflink":
            raise
        shutil.copy2(source, target)
        return "copy"


def patch_file(
    source: Path,
    target: Path,
    *,
    precision: int,
    clone_mode: str = "auto",
    require_reflink: bool,
) -> tuple[RewriteStats, str]:
    temporary = target.with_name(f".{target.name}.coord-tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        clone_method = clone_or_copy(
            source,
            temporary,
            clone_mode=clone_mode,
            require_reflink=require_reflink,
        )
        with h5py.File(temporary, "r+") as h5_file:
            stats = patch_open_file(h5_file, precision=precision)
            h5_file.flush()
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target)
        return stats, clone_method
    finally:
        if temporary.exists():
            temporary.unlink()


def discover_files(root: Path, splits: list[str], limit: int | None) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for split in splits:
        split_files = sorted(
            (root / split).glob("seq_*.h5"),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        if limit is not None:
            split_files = split_files[:limit]
        files.extend((split, path) for path in split_files)
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"])
    parser.add_argument("--precision", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--require-reflink", action="store_true")
    parser.add_argument(
        "--clone-mode",
        choices=("auto", "reflink", "copy"),
        default="auto",
        help="How to create writable outputs; use copy on filesystems without reflink.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    if args.in_place and args.output_root is not None:
        raise SystemExit("Use either --in-place or --output-root, not both")
    if args.write and not args.in_place and args.output_root is None:
        raise SystemExit("--write requires --output-root or explicit --in-place")
    output_root = source_root if args.in_place else (
        args.output_root.resolve() if args.output_root is not None else None
    )
    if output_root is not None and output_root != source_root and source_root in output_root.parents:
        raise SystemExit("Output root must not be nested inside source root")

    files = discover_files(source_root, args.splits, args.limit)
    aggregate = RewriteStats()
    rows: list[dict[str, Any]] = []
    for index, (split, source) in enumerate(files, start=1):
        with h5py.File(source, "r") as h5_file:
            already_patched = (
                h5_file.attrs.get("hot3d_prompt_coord_patch_schema") == PATCH_SCHEMA
            )
            if already_patched:
                preview = RewriteStats()
            else:
                texts = read_text_dataset(h5_file, "text_options")
                states = read_text_dataset(h5_file, "text_option_coord_state")
                groups = [int(value) for value in np.asarray(h5_file["text_option_group_id"]).reshape(-1)]
                _, _, _, preview = rewrite_options(texts, states, groups, precision=args.precision)

        status = "already_patched" if already_patched else "unchanged"
        clone_method = None
        target = source if output_root is None else output_root / split / source.name
        if args.write:
            if target != source and target.exists() and not args.overwrite:
                raise FileExistsError(f"Refusing to overwrite existing output: {target}")
            written, clone_method = patch_file(
                source,
                target,
                precision=args.precision,
                clone_mode=args.clone_mode,
                require_reflink=args.require_reflink,
            )
            if asdict(written) != asdict(preview):
                raise RuntimeError(f"Dry-run/write mismatch for {source}")
            status = "written" if written.options_changed else "copied_unchanged"
        aggregate.add(preview)
        rows.append(
            {
                "split": split,
                "source": str(source),
                "target": str(target),
                "status": status,
                "clone_method": clone_method,
                **asdict(preview),
            }
        )
        if index == 1 or index % args.progress_every == 0 or index == len(files):
            print(
                f"[hot3d-coord] {index}/{len(files)} {status} {split}/{source.name} "
                f"coords={preview.coords_seen} kept={preview.coords_kept} "
                f"dropped={preview.coords_dropped} options_dropped={preview.options_dropped}",
                flush=True,
            )

    report = {
        "schema": PATCH_SCHEMA,
        "mode": "write" if args.write else "dry_run",
        "source_root": str(source_root),
        "output_root": None if output_root is None else str(output_root),
        "files": len(files),
        "summary": asdict(aggregate),
        "results": rows,
    }
    print(json.dumps({key: report[key] for key in ("schema", "mode", "files", "summary")}, indent=2))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[hot3d-coord] wrote report {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
