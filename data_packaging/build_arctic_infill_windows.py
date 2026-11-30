#!/usr/bin/env python3
"""Materialize ARCTIC windows for reference-missing + detector-missing infill.

The ARCTIC p2 sequences are substantially longer than the 120-frame training
horizon.  This builder partitions each source sequence without overlap, keeps
windows where direct reconstruction is unavailable for at least one valid hand
frame, and requires the visual sidecar to provide an anchor for every hand that
needs infill.  Package/reference visibility is a hard missing override, while
the sidecar additionally identifies detector misses.  The sidecar is not copied:
``script/demo.py`` slices it from the window metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
DEFAULT_STAGE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "staging/arctic_abs40_min60_20260807"
)
DEFAULT_SOURCE_ROOT = DEFAULT_STAGE_ROOT / "ego/arctic"
DEFAULT_SIDECAR_ROOT = DEFAULT_STAGE_ROOT / "hamer_yolo_h5/arctic"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs/arctic_infill_inputs"


@dataclass(frozen=True)
class WindowRow:
    case_id: str
    seq: str
    join_key: str
    source_h5: str
    sidecar_h5: str
    output_h5: str
    source_length: int
    window_index: int
    window_start: int
    window_end: int
    length: int
    left_infill_frames: int
    right_infill_frames: int
    left_true_offimage_frames: int
    right_true_offimage_frames: int
    left_condition_frames: int
    right_condition_frames: int
    status: str


def _decode(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def _seq_sort_key(path: Path) -> tuple[int, str]:
    value = path.stem.removeprefix("seq_")
    return (int(value), value) if value.isdigit() else (10**12, value)


def _selected_sequences(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    result: set[str] = set()
    for value in values:
        for item in value.replace(",", " ").split():
            result.add(Path(item).stem.removeprefix("seq_"))
    return result


def _window_specs(
    *,
    length: int,
    valid: np.ndarray,
    reference_visible: np.ndarray,
    condition_visible: np.ndarray,
    window_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for window_index, start in enumerate(range(0, length, window_size)):
        end = min(start + window_size, length)
        window_valid = valid[start:end]
        window_reference = reference_visible[start:end]
        window_condition = condition_visible[start:end]
        # Reference-missing frames stay infill targets even if the detector fires.
        target = window_valid & (~window_reference | ~window_condition)
        true_offimage = window_valid & ~reference_visible[start:end]
        condition = window_condition & window_reference & window_valid
        target_hands = target.any(axis=0)
        anchor_hands = condition.any(axis=0)
        rows.append(
            {
                "window_index": window_index,
                "start": start,
                "end": end,
                "target_counts": target.sum(axis=0).astype(np.int64),
                "true_offimage_counts": true_offimage.sum(axis=0).astype(np.int64),
                "condition_counts": condition.sum(axis=0).astype(np.int64),
                "has_infill": bool(target.any()),
                "has_all_required_anchors": bool(
                    np.logical_or(~target_hands, anchor_hands).all()
                ),
            }
        )
    return rows


def _resolve_sidecar(split_root: Path, join_key: str, seq: str) -> Path:
    candidates = (
        split_root / f"{join_key}.h5",
        split_root / f"p2_{seq}.h5",
        split_root / f"seq_{seq}.h5",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No ARCTIC sidecar found; tried " + ", ".join(str(path) for path in candidates)
    )


def _read_protocol_arrays(
    source_path: Path,
    sidecar_path: Path,
) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray]:
    import h5py

    with h5py.File(source_path, "r") as source:
        length = int(source.attrs["length"])
        join_key = _decode(source.attrs.get("join_key", source_path.stem))
        valid = np.asarray(source["mask/hand_valid_mask"], dtype=bool)
        reference_visible = np.asarray(source["mask/has_bbx_mask"], dtype=bool)
    with h5py.File(sidecar_path, "r") as sidecar:
        sidecar_bbox_visible = np.asarray(
            sidecar["mask/has_bbx_mask"],
            dtype=bool,
        )
        sidecar_feature_visible = np.asarray(
            sidecar["mask/has_f_imgseq_mask"],
            dtype=bool,
        )
        condition_visible = sidecar_bbox_visible & sidecar_feature_visible

    expected = (length, 2)
    for name, value in (
        ("hand_valid_mask", valid),
        ("reference has_bbx_mask", reference_visible),
        ("sidecar has_bbx_mask", sidecar_bbox_visible),
        ("sidecar has_f_imgseq_mask", sidecar_feature_visible),
        ("combined sidecar condition", condition_visible),
    ):
        if tuple(value.shape) != expected:
            raise ValueError(
                f"{source_path}: expected {name} shape {expected}, got {value.shape}"
            )
    return length, join_key, valid, reference_visible, condition_visible


def _write_window(
    source_path: Path,
    output_path: Path,
    *,
    source_length: int,
    start: int,
    end: int,
    window_index: int,
    compression: str | None,
    overwrite: bool,
) -> str:
    from script.materialize_120h5_reconstruction import _write_one_window

    existed = output_path.is_file()
    _write_one_window(
        source_path,
        output_path,
        source_length=source_length,
        start=start,
        end=end,
        window_index=window_index,
        compression=compression,
        overwrite=overwrite,
        write_zero_text_embed=False,
        keep_text=True,
    )
    return "reused" if existed and not overwrite else "written"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--seq",
        action="append",
        help="Sequence id; repeat or pass comma-separated ids. Default: all.",
    )
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument(
        "--max-windows-per-seq",
        type=int,
        default=0,
        help="0 keeps every eligible non-overlapping window.",
    )
    parser.add_argument(
        "--selection",
        choices=("chronological", "most-infill"),
        default="chronological",
    )
    parser.add_argument(
        "--include-no-infill",
        action="store_true",
        help=(
            "Materialize every non-overlapping source window, including windows "
            "with no missing hand frames. This is intended for complete-sequence "
            "visualization; the benchmark default keeps only infill windows."
        ),
    )
    parser.add_argument(
        "--compression",
        choices=("none", "lzf", "gzip"),
        default="lzf",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.max_windows_per_seq < 0:
        raise ValueError("--max-windows-per-seq must be non-negative")

    source_split = args.source_root / args.split
    sidecar_split = args.sidecar_root / args.split
    if not source_split.is_dir():
        raise FileNotFoundError(source_split)
    if not sidecar_split.is_dir():
        raise FileNotFoundError(sidecar_split)

    selected = _selected_sequences(args.seq)
    source_paths = sorted(source_split.glob("seq_*.h5"), key=_seq_sort_key)
    if selected is not None:
        source_paths = [
            path
            for path in source_paths
            if path.stem.removeprefix("seq_") in selected
        ]
        found = {path.stem.removeprefix("seq_") for path in source_paths}
        missing = sorted(selected - found)
        if missing:
            raise FileNotFoundError(f"ARCTIC sequences not found: {missing}")
    if not source_paths:
        raise FileNotFoundError(f"No seq_*.h5 files under {source_split}")

    output_split = args.output_root / args.split
    manifest_path = args.manifest or args.output_root / f"{args.split}_manifest.json"
    compression = None if args.compression == "none" else args.compression
    result_rows: list[WindowRow] = []
    skipped_no_infill = 0
    skipped_no_anchor = 0

    for source_path in source_paths:
        seq = source_path.stem.removeprefix("seq_")
        # Read the authoritative join key once, then resolve its sidecar.
        import h5py

        with h5py.File(source_path, "r") as source:
            join_key = _decode(source.attrs.get("join_key", f"p2_{seq}"))
        sidecar_path = _resolve_sidecar(sidecar_split, join_key, seq)
        (
            source_length,
            join_key,
            valid,
            reference_visible,
            condition_visible,
        ) = _read_protocol_arrays(source_path, sidecar_path)
        specs = _window_specs(
            length=source_length,
            valid=valid,
            reference_visible=reference_visible,
            condition_visible=condition_visible,
            window_size=args.window_size,
        )
        skipped_no_infill += sum(not row["has_infill"] for row in specs)
        eligible = [
            row
            for row in specs
            if (
                (row["has_infill"] and row["has_all_required_anchors"])
                or (args.include_no_infill and not row["has_infill"])
            )
        ]
        skipped_no_anchor += sum(
            row["has_infill"] and not row["has_all_required_anchors"]
            for row in specs
        )
        if args.selection == "most-infill":
            eligible.sort(
                key=lambda row: (
                    -int(np.asarray(row["target_counts"]).sum()),
                    int(row["start"]),
                )
            )
        if args.max_windows_per_seq:
            eligible = eligible[: args.max_windows_per_seq]
        eligible.sort(key=lambda row: int(row["start"]))

        for row in eligible:
            start = int(row["start"])
            end = int(row["end"])
            window_index = int(row["window_index"])
            output_path = output_split / (
                f"seq_{seq}_w{window_index:04d}_s{start:06d}_e{end:06d}.h5"
            )
            status = "dry_run"
            if not args.dry_run:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                status = _write_window(
                    source_path,
                    output_path,
                    source_length=source_length,
                    start=start,
                    end=end,
                    window_index=window_index,
                    compression=compression,
                    overwrite=args.overwrite,
                )
            target_counts = np.asarray(row["target_counts"])
            true_offimage_counts = np.asarray(row["true_offimage_counts"])
            condition_counts = np.asarray(row["condition_counts"])
            case_id = output_path.stem
            result = WindowRow(
                case_id=case_id,
                seq=seq,
                join_key=join_key,
                source_h5=str(source_path.resolve()),
                sidecar_h5=str(sidecar_path.resolve()),
                output_h5=str(output_path.resolve()),
                source_length=source_length,
                window_index=window_index,
                window_start=start,
                window_end=end,
                length=end - start,
                left_infill_frames=int(target_counts[0]),
                right_infill_frames=int(target_counts[1]),
                left_true_offimage_frames=int(true_offimage_counts[0]),
                right_true_offimage_frames=int(true_offimage_counts[1]),
                left_condition_frames=int(condition_counts[0]),
                right_condition_frames=int(condition_counts[1]),
                status=status,
            )
            result_rows.append(result)
            print(
                f"[{status}] seq_{seq} [{start},{end}) "
                f"infill={target_counts.tolist()} condition={condition_counts.tolist()} "
                f"-> {output_path}",
                flush=True,
            )

    manifest = {
        "protocol": "arctic_reference_and_sidecar_missing_nonoverlap_v3",
        "split": args.split,
        "window_size": args.window_size,
        "source_root": str(args.source_root.resolve()),
        "sidecar_root": str(args.sidecar_root.resolve()),
        "routing": (
            "direct iff reference has_bbx_mask and sidecar has_bbx_mask & "
            "has_f_imgseq_mask; reference-missing or detector-missing frames "
            "use infill"
        ),
        "reference_visibility": "source mask.has_bbx_mask (hard routing override)",
        "conditioning_visibility": (
            "sidecar mask.has_bbx_mask & mask.has_f_imgseq_mask"
        ),
        "requires_visual_anchor_for_every_hand_with_infill": True,
        "selection": args.selection,
        "max_windows_per_seq": args.max_windows_per_seq,
        "include_no_infill": args.include_no_infill,
        "num_source_sequences": len(source_paths),
        "num_windows": len(result_rows),
        "skipped_windows_without_infill": skipped_no_infill,
        "skipped_infill_windows_without_all_hand_anchors": skipped_no_anchor,
        "total_infill_hand_frames": sum(
            row.left_infill_frames + row.right_infill_frames for row in result_rows
        ),
        "total_true_offimage_hand_frames": sum(
            row.left_true_offimage_frames + row.right_true_offimage_frames
            for row in result_rows
        ),
        "windows": [asdict(row) for row in result_rows],
        "sequences": [asdict(row) for row in result_rows],
    }
    if not args.dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Manifest: {manifest_path}", flush=True)
    print(
        f"Summary: sequences={len(source_paths)} windows={len(result_rows)} "
        f"infill_hand_frames={manifest['total_infill_hand_frames']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
