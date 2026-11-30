#!/usr/bin/env python3
"""Patch ARCTIC p2 ego prompt coordinate ratios stored in HDF5 files."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_INPUT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego/arctic/train"
)

COORD_PATTERN = re.compile(
    r"<\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*>"
)
TEXT_DATASET_NAME_HINTS = (
    "caption",
    "text",
    "prompt",
    "description",
    "coord",
    "option",
)
HEAVY_NON_TEXT_TOP_LEVEL = {
    "hamer_meta",
    "mano_params_c",
    "mano_params_w",
    "mask",
}


@dataclass
class TextChange:
    location: str
    count: int
    old_example: str
    new_example: str


@dataclass
class CoordRatioChange:
    location: str
    shape: tuple[int, ...]
    old_example: list[list[float]]
    new_example: list[list[float]]


@dataclass
class FileReport:
    path: Path
    status: str
    meta: dict[str, Any] = field(default_factory=dict)
    first_img_shape: tuple[int, ...] | None = None
    text_embeds_shape: tuple[int, ...] | None = None
    text_changes: list[TextChange] = field(default_factory=list)
    coord_ratio_changes: list[CoordRatioChange] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.text_changes or self.coord_ratio_changes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Dry-run or patch ARCTIC p2 ego HDF5 prompt coordinates. "
            "Only string fields containing <x,y> and coord_ratio datasets are touched."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"HDF5 file or directory to scan (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="apply changes in place; without this flag the script is a dry-run",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.3,
        help="old coordinates were multiplied by this scale (default: 0.3)",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=4,
        help="decimal places for rewritten prompt coordinates (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most N files, useful for smoke tests",
    )
    parser.add_argument(
        "--max-examples-per-file",
        type=int,
        default=4,
        help="maximum changed fields printed per file (default: 4)",
    )
    parser.add_argument(
        "--show-skipped",
        action="store_true",
        help="also print files skipped by the ARCTIC p2 ego filter",
    )
    parser.add_argument(
        "--scan-heavy-subtrees",
        action="store_true",
        help=(
            "also recurse into hamer_meta/mask/mano groups; default skips these "
            "non-text subtrees for speed"
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="print progress every N files (default: 25)",
    )
    return parser.parse_args()


def discover_files(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser()
    if input_path.is_file():
        if input_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise SystemExit(f"Input file is not .h5/.hdf5: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise SystemExit(f"Input path does not exist: {input_path}")
    return sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )


def decode_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.ndarray) and value.shape == ():
        return decode_text(value.item())
    return None


def normalize_meta_value(value: Any) -> Any:
    text = decode_text(value)
    if text is not None:
        return text
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.shape == ():
        return normalize_meta_value(value.item())
    return value


def normalize_bool(value: Any) -> bool | None:
    value = normalize_meta_value(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    return None


def normalize_int(value: Any) -> int | None:
    value = normalize_meta_value(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def read_meta(h5_file: h5py.File) -> dict[str, Any]:
    meta_sources = []
    if "meta" in h5_file and isinstance(h5_file["meta"], h5py.Group):
        meta_sources.append(h5_file["meta"].attrs)
    meta_sources.append(h5_file.attrs)

    meta: dict[str, Any] = {}
    for key in ("dataset_id", "setup", "is_ego", "view_idx", "seq_id", "subject", "sequence_name"):
        for attrs in meta_sources:
            if key in attrs:
                meta[key] = normalize_meta_value(attrs[key])
                break
    return meta


def is_target_file(meta: dict[str, Any]) -> bool:
    dataset_id = str(meta.get("dataset_id", "")).strip().lower()
    setup = str(meta.get("setup", "")).strip().lower()
    is_ego = normalize_bool(meta.get("is_ego"))
    view_idx = normalize_int(meta.get("view_idx"))
    return dataset_id == "arctic" and setup == "p2" and (is_ego is True or view_idx == 0)


def rewrite_coord_text(text: str, scale: float, precision: int) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        x = float(match.group(1)) / scale
        y = float(match.group(2)) / scale
        return f"<{x:.{precision}f},{y:.{precision}f}>"

    return COORD_PATTERN.sub(repl, text), count


def encode_like(original: Any, text: str) -> Any:
    if isinstance(original, (bytes, np.bytes_)):
        return text.encode("utf-8")
    return text


def rewrite_attr_value(value: Any, scale: float, precision: int) -> tuple[Any, int, str, str]:
    text = decode_text(value)
    if text is not None:
        new_text, count = rewrite_coord_text(text, scale, precision)
        if count == 0:
            return value, 0, "", ""
        return encode_like(value, new_text), count, text, new_text

    if isinstance(value, np.ndarray) and (
        h5py.check_string_dtype(value.dtype) is not None or value.dtype.kind in {"S", "U", "O"}
    ):
        new_value = value.astype(object, copy=True)
        total = 0
        old_example = ""
        new_example = ""
        for index in np.ndindex(value.shape):
            item = value[index]
            item_text = decode_text(item)
            if item_text is None:
                continue
            new_text, count = rewrite_coord_text(item_text, scale, precision)
            if count == 0:
                continue
            if not old_example:
                old_example = item_text
                new_example = new_text
            new_value[index] = encode_like(item, new_text)
            total += count
        if total == 0:
            return value, 0, "", ""
        return new_value, total, old_example, new_example

    return value, 0, "", ""


def scan_attrs(
    obj: h5py.File | h5py.Group | h5py.Dataset,
    location_prefix: str,
    scale: float,
    precision: int,
    write: bool,
) -> list[TextChange]:
    changes: list[TextChange] = []
    for key in list(obj.attrs.keys()):
        location = f"attr:{location_prefix}{key}"
        if is_embedding_metadata_location(location):
            continue
        value = obj.attrs[key]
        new_value, count, old_example, new_example = rewrite_attr_value(value, scale, precision)
        if count == 0:
            continue
        if write:
            obj.attrs.modify(key, new_value)
        changes.append(
            TextChange(
                location=location,
                count=count,
                old_example=old_example,
                new_example=new_example,
            )
        )
    return changes


def is_string_dataset(dataset: h5py.Dataset) -> bool:
    return h5py.check_string_dtype(dataset.dtype) is not None or dataset.dtype.kind in {"S", "U", "O"}


def is_patchable_string_dataset(dataset: h5py.Dataset) -> bool:
    name = dataset.name.rsplit("/", 1)[-1].lower()
    return any(hint in name for hint in TEXT_DATASET_NAME_HINTS)


def is_embedding_metadata_location(location: str) -> bool:
    lower = location.lower()
    return "text_embed" in lower or "text_embedding" in lower or "embedding_metadata" in lower


def rewrite_string_dataset(
    dataset: h5py.Dataset,
    scale: float,
    precision: int,
    write: bool,
) -> tuple[TextChange | None, str | None]:
    if is_embedding_metadata_location(f"dataset:{dataset.name}"):
        return None, None
    if not is_patchable_string_dataset(dataset):
        return None, None
    if not is_string_dataset(dataset):
        return None, None

    data = dataset[()]
    scalar_text = decode_text(data)
    if scalar_text is not None:
        new_text, count = rewrite_coord_text(scalar_text, scale, precision)
        if count == 0:
            return None, None
        if write:
            dataset[()] = encode_like(data, new_text)
        return (
            TextChange(
                location=f"dataset:{dataset.name}",
                count=count,
                old_example=scalar_text,
                new_example=new_text,
            ),
            None,
        )

    if not isinstance(data, np.ndarray):
        return None, None

    new_data = data.astype(object, copy=True)
    total = 0
    old_example = ""
    new_example = ""
    too_long = False
    for index in np.ndindex(data.shape):
        item = data[index]
        item_text = decode_text(item)
        if item_text is None:
            continue
        new_text, count = rewrite_coord_text(item_text, scale, precision)
        if count == 0:
            continue
        if not old_example:
            old_example = item_text
            new_example = new_text
        encoded = encode_like(item, new_text)
        if dataset.dtype.kind == "S" and len(encoded) > dataset.dtype.itemsize:
            too_long = True
        new_data[index] = encoded
        total += count

    if total == 0:
        return None, None
    change = TextChange(
        location=f"dataset:{dataset.name}",
        count=total,
        old_example=old_example,
        new_example=new_example,
    )
    if too_long:
        return change, (
            f"{dataset.name}: rewritten text exceeds fixed string dtype {dataset.dtype}; "
            "not written"
        )
    if write:
        dataset[...] = new_data
    return change, None


def coord_ratio_example(array: np.ndarray) -> list[list[float]]:
    if array.size == 0:
        return []
    pairs = array.reshape(-1, array.shape[-1])[:3]
    return [[float(x), float(y)] for x, y in pairs]


def rewrite_coord_ratio_dataset(
    dataset: h5py.Dataset,
    scale: float,
    write: bool,
) -> CoordRatioChange | None:
    if dataset.name.rsplit("/", 1)[-1] != "coord_ratio":
        return None
    if len(dataset.shape) == 0 or dataset.shape[-1] != 2:
        return None
    if not np.issubdtype(dataset.dtype, np.number):
        return None

    old = np.asarray(dataset[()])
    new = old / scale
    if write:
        dataset[...] = new.astype(dataset.dtype, copy=False)
    return CoordRatioChange(
        location=f"dataset:{dataset.name}",
        shape=tuple(int(dim) for dim in dataset.shape),
        old_example=coord_ratio_example(old),
        new_example=coord_ratio_example(new),
    )


def iter_relevant_objects(
    group: h5py.Group,
    *,
    scan_heavy_subtrees: bool,
    prefix: str = "",
):
    for name, obj in group.items():
        path = f"{prefix}/{name}" if prefix else name
        yield path, obj
        top_level = path.split("/", 1)[0]
        if (
            isinstance(obj, h5py.Group)
            and (scan_heavy_subtrees or top_level not in HEAVY_NON_TEXT_TOP_LEVEL)
        ):
            yield from iter_relevant_objects(
                obj,
                scan_heavy_subtrees=scan_heavy_subtrees,
                prefix=path,
            )


def process_file(path: Path, args: argparse.Namespace) -> FileReport:
    report = FileReport(path=path, status="skipped")
    mode = "r+" if args.write else "r"
    try:
        with h5py.File(path, mode) as h5_file:
            report.meta = read_meta(h5_file)
            if "first_img" in h5_file and isinstance(h5_file["first_img"], h5py.Dataset):
                report.first_img_shape = tuple(int(dim) for dim in h5_file["first_img"].shape)
            if "text_embeds" in h5_file and isinstance(h5_file["text_embeds"], h5py.Dataset):
                report.text_embeds_shape = tuple(int(dim) for dim in h5_file["text_embeds"].shape)

            if not is_target_file(report.meta):
                return report

            report.status = "target"
            report.text_changes.extend(
                scan_attrs(h5_file, "/", args.scale, args.precision, args.write)
            )

            for name, obj in iter_relevant_objects(
                h5_file,
                scan_heavy_subtrees=args.scan_heavy_subtrees,
            ):
                location_prefix = f"/{name}/"
                report.text_changes.extend(
                    scan_attrs(obj, location_prefix, args.scale, args.precision, args.write)
                )
                if isinstance(obj, h5py.Dataset):
                    text_change, error = rewrite_string_dataset(
                        obj,
                        args.scale,
                        args.precision,
                        args.write,
                    )
                    if text_change is not None:
                        report.text_changes.append(text_change)
                    if error:
                        report.errors.append(error)
                    coord_change = rewrite_coord_ratio_dataset(obj, args.scale, args.write)
                    if coord_change is not None:
                        report.coord_ratio_changes.append(coord_change)

    except Exception as exc:  # noqa: BLE001 - keep per-file batch runs going.
        report.status = "error"
        report.errors.append(f"{type(exc).__name__}: {exc}")
    return report


def shorten(text: str, max_len: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def print_report(report: FileReport, args: argparse.Namespace) -> None:
    prefix = "WRITE" if args.write else "DRY-RUN"
    if report.status == "skipped":
        if args.show_skipped:
            print(f"[{prefix}] SKIP {report.path}")
        return

    print(f"[{prefix}] {report.path}")
    print(
        "  meta "
        f"dataset_id={report.meta.get('dataset_id')!r} "
        f"setup={report.meta.get('setup')!r} "
        f"is_ego={report.meta.get('is_ego')!r} "
        f"view_idx={report.meta.get('view_idx')!r} "
        f"seq_id={report.meta.get('seq_id')!r}"
    )
    print(f"  first_img_shape={report.first_img_shape} text_embeds_shape={report.text_embeds_shape}")

    shown = 0
    for change in report.text_changes[: args.max_examples_per_file]:
        shown += 1
        print(f"  {change.location} coords={change.count}")
        print(f"    old: {shorten(change.old_example)}")
        print(f"    new: {shorten(change.new_example)}")
    for change in report.coord_ratio_changes[: max(0, args.max_examples_per_file - shown)]:
        print(f"  {change.location} shape={change.shape}")
        print(f"    old: {change.old_example}")
        print(f"    new: {change.new_example}")

    remaining = len(report.text_changes) + len(report.coord_ratio_changes) - args.max_examples_per_file
    if remaining > 0:
        print(f"  ... {remaining} more changed field(s)")
    if not report.changed and report.status != "error":
        print("  no matching prompt coordinates or coord_ratio datasets")
    for error in report.errors:
        print(f"  ERROR {error}")


def main() -> int:
    args = parse_args()
    if args.scale == 0:
        raise SystemExit("--scale must be non-zero")

    files = discover_files(args.input)
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        print(f"No HDF5 files found under {args.input}", file=sys.stderr)
        return 1

    mode_text = "WRITE" if args.write else "DRY-RUN"
    print(f"Mode: {mode_text}")
    print(f"Input files: {len(files)}")
    print(f"Formula: new_x = old_x / {args.scale:g}, new_y = old_y / {args.scale:g}")
    print()

    reports: list[FileReport] = []
    for idx, path in enumerate(files, start=1):
        report = process_file(path, args)
        reports.append(report)
        print_report(report, args)
        if args.progress_every > 0 and idx % args.progress_every == 0:
            print(f"Progress: {idx}/{len(files)}")

    targets = [report for report in reports if report.status == "target"]
    changed = [report for report in targets if report.changed]
    errors = [report for report in reports if report.errors]
    text_embeds_changed = [
        report for report in changed if report.text_embeds_shape is not None
    ]
    text_fields = sum(len(report.text_changes) for report in changed)
    coord_datasets = sum(len(report.coord_ratio_changes) for report in changed)
    coord_mentions = sum(
        sum(change.count for change in report.text_changes)
        for report in changed
    )

    print()
    print("Summary")
    print(f"  files_scanned={len(reports)}")
    print(f"  target_files={len(targets)}")
    print(f"  changed_files={len(changed)}")
    print(f"  changed_text_fields={text_fields}")
    print(f"  changed_text_coord_mentions={coord_mentions}")
    print(f"  changed_coord_ratio_datasets={coord_datasets}")
    print(f"  files_with_text_embeds_changed={len(text_embeds_changed)}")
    print(f"  files_with_errors={len(errors)}")

    if text_embeds_changed:
        print()
        print(
            "WARNING: changed files contain text_embeds. The training loader selects "
            "cached text_embeds as text_embed, while coord_ratio is parsed from the "
            "patched caption/text_options. Regenerate text embeddings or update the "
            "embedding cache to keep prompt text and embedding semantics aligned."
        )
    if not args.write:
        print()
        print("Dry-run only. Re-run with --write to apply changes in place.")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
