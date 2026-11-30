"""Recover unreadable HOT3D frames into an opt-in local evaluation overlay.

Uses H5 raw_timestamp_ns to match the existing exported JPEG frames exactly.
JPEG recovery is lossy relative to the original PNG; provenance is retained.
Never modifies source RGB, H5, or the export. Publishes a whole sequence only
after validating alignment against every readable original frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TimestampUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("Timestamp index must contain only plain integers")


def recover_sequence(
    source_h5: Path,
    readonly_rgb_root: Path,
    export_root: Path,
    overlay_root: Path,
    max_alignment_mae: float = 2.0,
) -> dict:
    if not np.isfinite(max_alignment_mae) or max_alignment_mae <= 0:
        raise ValueError("max_alignment_mae must be finite and positive")
    source_h5 = source_h5.expanduser().resolve()
    readonly_rgb_root = readonly_rgb_root.expanduser().resolve()
    export_root = export_root.expanduser().resolve()
    overlay_root = overlay_root.expanduser().resolve()
    if (
        source_h5.parent.parent.name != "hot3d"
        or not re.fullmatch(r"seq_[0-9]+", source_h5.stem)
        or source_h5.parent.name not in {"train", "val", "test"}
    ):
        raise ValueError("Expected a hot3d/<split>/seq_N.h5 package")
    relative = Path("hot3d") / source_h5.parent.name / source_h5.stem
    original_dir = readonly_rgb_root / relative
    target = overlay_root / relative
    for source in (readonly_rgb_root, export_root, source_h5.parent):
        if target.is_relative_to(source):
            raise ValueError(f"Overlay must be outside source trees: {target}")

    with h5py.File(source_h5, "r") as handle:
        timestamps = [int(value) for value in handle["meta/raw_timestamp_ns"][:]]
        recording = handle["meta"].attrs["hot3d_sequence_id"]
        if isinstance(recording, bytes):
            recording = recording.decode()
        names = [Path(value).name for value in handle["image_paths"].asstr()[:]]
        length = int(handle["meta"].attrs["length"])
    if not re.fullmatch(r"[a-zA-Z0-9_]+", str(recording)):
        raise ValueError(f"Invalid recording ID: {recording!r}")
    if len(timestamps) != length or names != [f"{i:06d}.png" for i in range(length)]:
        raise ValueError("H5 frame paths/timestamps are not a complete base sequence")
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("H5 timestamps are not strictly increasing")

    recording_dir = export_root / str(recording)
    timestamp_index = recording_dir / "tt_list.pkl"
    with timestamp_index.open("rb") as stream:
        exported_timestamps = TimestampUnpickler(stream).load()
    if not isinstance(exported_timestamps, list) or not all(
        type(value) is int for value in exported_timestamps
    ):
        raise ValueError("Export timestamp index must be a list of integers")
    if len(set(exported_timestamps)) != len(exported_timestamps):
        raise ValueError(
            "Export has duplicate timestamps; alignment would be ambiguous"
        )
    index = {timestamp: i for i, timestamp in enumerate(exported_timestamps)}
    comparisons = []
    repairs = []
    image_shape = None
    # Validate all timestamps and all intact PNG/JPEG pairs before publishing.
    for name, timestamp in zip(names, timestamps):
        if timestamp not in index:
            raise ValueError(f"No exact export timestamp match for {name}: {timestamp}")
        export_idx = index[timestamp]
        jpeg = recording_dir / "extracted_images" / f"{export_idx:04d}.jpg"
        recovered = cv2.imread(str(jpeg), cv2.IMREAD_COLOR)
        if recovered is None:
            raise ValueError(f"Cannot decode recovery source: {jpeg}")
        if image_shape is None:
            image_shape = recovered.shape
        if recovered.shape != image_shape:
            raise ValueError(f"Inconsistent export dimensions: {jpeg}")
        original = original_dir / name
        original_image = (
            cv2.imread(str(original), cv2.IMREAD_COLOR)
            if original.is_file() and original.stat().st_size > 0
            else None
        )
        if original_image is not None:
            if original_image.shape != recovered.shape:
                raise ValueError(f"Original/export shape mismatch: {name}")
            mae = float(np.abs(original_image.astype(np.int16) - recovered).mean())
            if mae > max_alignment_mae:
                raise ValueError(
                    f"Original/export alignment check failed: {name}, MAE={mae}"
                )
            comparisons.append({"frame": name, "export_index": export_idx, "mae": mae})
            continue
        repairs.append(
            {
                "frame": name,
                "timestamp_ns": timestamp,
                "export_index": export_idx,
                "source_jpeg": str(jpeg),
                "source_jpeg_sha256": sha256_file(jpeg),
                "original_path": str(original),
                "original_size": (
                    original.stat().st_size if original.is_file() else None
                ),
            }
        )
    if len(comparisons) < 3:
        raise ValueError(
            "Need at least three intact original frames to validate alignment"
        )
    if not repairs:
        return {"repaired_frames": 0, "overlay_dir": str(target)}

    manifest = {
        "schema_version": 1,
        "recovery_method": "exact_h5_timestamp_to_exported_jpeg",
        "lossy_recovery": True,
        "source_h5": str(source_h5),
        "source_h5_sha256": sha256_file(source_h5),
        "timestamp_index": str(timestamp_index),
        "timestamp_index_sha256": sha256_file(timestamp_index),
        "recording": str(recording),
        "num_frames": length,
        "image_shape": list(image_shape),
        "repaired_frames": len(repairs),
        "max_alignment_mae": max_alignment_mae,
        "alignment_checks": comparisons,
        "repairs": repairs,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{target.name}.repair-", dir=target.parent
    ) as tmp:
        staging = Path(tmp) / target.name
        staging.mkdir()
        for repair in repairs:
            jpeg = Path(repair["source_jpeg"])
            if sha256_file(jpeg) != repair["source_jpeg_sha256"]:
                raise RuntimeError(f"Recovery source changed during validation: {jpeg}")
            pixels = cv2.imread(str(jpeg), cv2.IMREAD_COLOR)
            out = staging / repair["frame"]
            if pixels is None or not cv2.imwrite(str(out), pixels):
                raise RuntimeError(f"Could not write repaired frame: {out}")
            if not np.array_equal(cv2.imread(str(out), cv2.IMREAD_COLOR), pixels):
                raise RuntimeError(f"PNG round-trip validation failed: {out}")
            repair["png_sha256"] = sha256_file(out)
        (staging / "repair_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if target.exists():
            # Do not overwrite existing user images. Identical reruns are a no-op.
            existing_manifest = target / "repair_manifest.json"
            if (
                not existing_manifest.is_file()
                or json.loads(existing_manifest.read_text(encoding="utf-8")) != manifest
            ):
                raise FileExistsError(
                    f"Different/unrecognized overlay already exists: {target}"
                )
            expected_names = {row["frame"] for row in repairs} | {
                "repair_manifest.json"
            }
            if {path.name for path in target.iterdir()} != expected_names or any(
                sha256_file(target / row["frame"]) != row["png_sha256"]
                for row in repairs
            ):
                raise FileExistsError(f"Existing overlay has changed: {target}")
        else:
            os.rename(staging, target)
    return {
        "repaired_frames": len(repairs),
        "overlay_dir": str(target),
        "alignment_checks": len(comparisons),
        "lossy_recovery": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--readonly-rgb-root", type=Path, required=True)
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--overlay-root", type=Path, required=True)
    parser.add_argument("--max-alignment-mae", type=float, default=2.0)
    args = parser.parse_args()
    print(
        json.dumps(
            recover_sequence(
                args.source_h5,
                args.readonly_rgb_root,
                args.export_root,
                args.overlay_root,
                args.max_alignment_mae,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
