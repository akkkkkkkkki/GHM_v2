#!/usr/bin/env python3
"""Build the refit HOT3D HandFlow train263 symlink view.

The complete HOT3D Clips test package contains 333 clips.  HandFlow holds out
five complete recordings (70 clips); this view exposes only the complementary
263 clips for adaptation while preserving the original ``test`` split name so
that the matching side-corrected shared-YOLO sidecars are resolved from
``hot3d/test``.  Official-v7 remains the external evaluation target; this view
matches the refit latent parameterization of the checkpoint being continued.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import h5py

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.eval_metrics.eval_hot3d_common70 import (
    COMMON_RECORDING_CLIP_COUNTS,
    decode_h5_scalar,
    sequence_number,
)


DEFAULT_SOURCE_DIR = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d/test"
)
DEFAULT_YOLO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "hamer_yolo_h5_hot3d_gt_bipartite_reassigned_v2"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/"
    "hot3d_refit_handflow_train263_20260918"
)
DEFAULT_COMMON70_CACHE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/handflow_hot3d_common70"
)
SCHEMA = "hot3d_refit_handflow_train263_symlink_view_v1"


def selection_sha256(rows: list[dict[str, Any]]) -> str:
    text = "\n".join(f"{row['filename']}\t{row['recording']}" for row in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def scan_source(source_dir: Path, yolo_root: Path) -> list[dict[str, Any]]:
    paths = sorted(source_dir.glob("seq_*.h5"), key=sequence_number)
    if len(paths) != 333:
        raise RuntimeError(f"Expected 333 refit HOT3D clips, got {len(paths)}")

    rows: list[dict[str, Any]] = []
    join_keys: set[str] = set()
    for path in paths:
        with h5py.File(path, "r") as handle:
            for attribute in (
                "hot3d_left_beta_refit_complete",
                "hot3d_left_camera_fix_complete",
                "hot3d_offimage_fill_complete",
            ):
                if not bool(handle.attrs.get(attribute, False)):
                    raise ValueError(f"Missing {attribute}=true in refit package: {path}")
            if str(handle.attrs.get("dataset_schema_version")) != "genhand_ego_v6":
                raise ValueError(f"Unexpected dataset schema in {path}")
            recording = str(
                decode_h5_scalar(handle["meta"].attrs["hot3d_sequence_id"])
            )
            seq = int(handle["meta"].attrs["seq_idx"])
            join_key = str(decode_h5_scalar(handle.attrs["join_key"]))
            length = int(handle.attrs["length"])
        if path.stem != f"seq_{seq}":
            raise ValueError(f"Filename/seq_idx mismatch: {path} vs {seq}")
        if join_key in join_keys:
            raise ValueError(f"Duplicate HOT3D join key: {join_key}")
        join_keys.add(join_key)
        sidecar = yolo_root / "hot3d" / "test" / f"{join_key}.h5"
        if not sidecar.is_file():
            raise FileNotFoundError(f"Missing shared-YOLO sidecar for {path}: {sidecar}")
        rows.append(
            {
                "seq": seq,
                "filename": path.name,
                "recording": recording,
                "join_key": join_key,
                "length": length,
                "source": str(path.resolve()),
                "yolo_sidecar": str(sidecar.resolve()),
            }
        )
    return rows


def split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    common70 = [
        row for row in rows if row["recording"] in COMMON_RECORDING_CLIP_COUNTS
    ]
    observed = Counter(row["recording"] for row in common70)
    expected = Counter(COMMON_RECORDING_CLIP_COUNTS)
    if observed != expected:
        raise RuntimeError(
            "HandFlow common70 recording membership drift: "
            f"expected={dict(sorted(expected.items()))}, "
            f"observed={dict(sorted(observed.items()))}"
        )
    heldout_names = {row["filename"] for row in common70}
    train263 = [row for row in rows if row["filename"] not in heldout_names]
    if len(common70) != 70 or len(train263) != 263:
        raise RuntimeError(
            f"Expected 263/70 split, got train={len(train263)} heldout={len(common70)}"
        )
    return train263, common70


def verify_common70_cache(common70: list[dict[str, Any]], root: Path | None) -> None:
    if root is None:
        return
    if not root.is_dir():
        raise FileNotFoundError(f"HandFlow common70 cache root does not exist: {root}")
    cached = {
        path.name
        for path in root.glob("seq_*")
        if path.is_dir() and path.name.removeprefix("seq_").isdigit()
    }
    expected = {Path(row["filename"]).stem for row in common70}
    if cached != expected:
        raise RuntimeError(
            "HandFlow cache/common70 metadata split mismatch: "
            f"cache_only={sorted(cached - expected)}, "
            f"metadata_only={sorted(expected - cached)}"
        )


def validate_view(view_dir: Path, train263: list[dict[str, Any]]) -> None:
    expected = {row["filename"]: Path(row["source"]) for row in train263}
    observed = {path.name: path for path in view_dir.glob("*.h5")}
    if set(observed) != set(expected):
        raise RuntimeError(
            "train263 view membership mismatch: "
            f"view_only={sorted(set(observed) - set(expected))}, "
            f"missing={sorted(set(expected) - set(observed))}"
        )
    for name, path in observed.items():
        if not path.is_symlink():
            raise RuntimeError(f"View entry is not a symlink: {path}")
        if path.resolve() != expected[name].resolve():
            raise RuntimeError(
                f"Wrong symlink target for {path}: {path.resolve()} != {expected[name]}"
            )


def materialize_view(view_dir: Path, train263: list[dict[str, Any]]) -> None:
    view_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {row["filename"] for row in train263}
    extras = [path for path in view_dir.glob("*.h5") if path.name not in expected_names]
    if extras:
        raise RuntimeError(
            "Refusing to remove unexpected H5 entries from the output view: "
            + ", ".join(str(path) for path in extras[:10])
        )
    for row in train263:
        link = view_dir / row["filename"]
        target = Path(row["source"])
        if link.is_symlink() or link.exists():
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise RuntimeError(f"Refusing to overwrite existing path: {link}")
            continue
        link.symlink_to(target)
    validate_view(view_dir, train263)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--yolo-root", type=Path, default=DEFAULT_YOLO_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--common70-cache-root",
        type=Path,
        default=DEFAULT_COMMON70_CACHE_ROOT,
        help="Existing HandFlow output used only to cross-check the frozen 70 IDs.",
    )
    parser.add_argument(
        "--skip-common70-cache-check",
        action="store_true",
        help="Use only the five frozen recording IDs when the HandFlow cache is unavailable.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate an already materialized view without creating links.",
    )
    args = parser.parse_args()

    source_dir = args.source_dir.expanduser().resolve()
    yolo_root = args.yolo_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    view_dir = output_root / "hot3d" / "test"
    rows = scan_source(source_dir, yolo_root)
    train263, common70 = split_rows(rows)
    verify_common70_cache(
        common70,
        None
        if args.skip_common70_cache_check
        else args.common70_cache_root.expanduser().resolve(),
    )

    if args.check_only:
        validate_view(view_dir, train263)
        manifest_path = output_root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema") != SCHEMA
            or manifest.get("counts") != {"all333": 333, "train263": 263, "common70": 70}
            or manifest.get("train263_selection_sha256") != selection_sha256(train263)
            or manifest.get("common70_selection_sha256") != selection_sha256(common70)
        ):
            raise RuntimeError(f"Stale or incompatible split manifest: {manifest_path}")
    else:
        materialize_view(view_dir, train263)
        manifest = {
            "schema": SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_dir": str(source_dir),
            "view_dir": str(view_dir),
            "yolo_root": str(yolo_root),
            "split_definition": {
                "protocol": "HandFlow-style recording-disjoint split",
                "source": "script/eval_metrics/eval_hot3d_common70.py",
                "common70_recording_clip_counts": dict(COMMON_RECORDING_CLIP_COUNTS),
                "note": (
                    "The directory remains named hot3d/test so external visual "
                    "conditioning resolves the original test-split sidecars. "
                    "This is refit training supervision; official-v7 joints "
                    "remain the final evaluation target."
                ),
            },
            "counts": {"all333": 333, "train263": 263, "common70": 70},
            "train263_selection_sha256": selection_sha256(train263),
            "common70_selection_sha256": selection_sha256(common70),
            "train263": train263,
            "common70": common70,
        }
        atomic_json(output_root / "manifest.json", manifest)

    print(
        f"[hot3d-split] all=333 train={len(train263)} heldout={len(common70)} "
        f"view={view_dir} status={'checked' if args.check_only else 'ready'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
