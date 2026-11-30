#!/usr/bin/env python3
"""Validate exact main/text/visual/scene joins for the Xperience delivery."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience"
)


def decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_manifest(
    path: Path,
    *,
    num_shards: int,
    shard_id: int,
    limit: int | None,
) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["seq_idx"]) % num_shards == shard_id:
                rows.append(row)
    rows.sort(key=lambda row: int(row["seq_idx"]))
    return rows if limit is None else rows[:limit]


def validate_main(path: Path, row: dict[str, Any]) -> tuple[int, int]:
    with h5py.File(path, "r") as h5_file:
        length = int(row["length"])
        expected_attrs = {
            "status": "complete",
            "dataset_id": "xperience",
            "dataset_schema_version": "genhand_ego_v6",
            "join_key": str(row["join_key"]),
            "split": str(row["split"]),
            "sequence_id": str(row["action_id"]),
            "length": length,
        }
        for key, expected in expected_attrs.items():
            if decode(h5_file.attrs.get(key, "")) != str(expected):
                raise RuntimeError(f"main attr mismatch {key}")
        required_shapes = {
            "image_paths": (length,),
            "mano_params_c/pose": (length, 2, 45),
            "mano_params_w/pose": (length, 2, 45),
            "T_w2c_raw": (length, 4, 4),
            "K_fullimg": (3, 3),
            "mask/hand_valid_mask": (length, 2),
            "condition_mask/has_cam_mask": (length,),
            "text_embeds": (1, 77, 1024),
            "text_options": (1,),
        }
        for key, shape in required_shapes.items():
            if key not in h5_file or tuple(h5_file[key].shape) != shape:
                actual = tuple(h5_file[key].shape) if key in h5_file else None
                raise RuntimeError(f"main {key}={actual}, expected {shape}")
        if h5_file["text_embeds"].dtype != np.float32:
            raise RuntimeError("main text_embeds is not float32")
        if bool(h5_file.attrs.get("text_embeds_pending", True)):
            raise RuntimeError("main text embedding is pending")
        hand_valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=np.bool_)
        if float(hand_valid.any(axis=1).mean()) < 0.5:
            raise RuntimeError("main strict MANO coverage below 50 percent")
        return length, int(hand_valid.any(axis=1).sum())


def validate_visual(
    path: Path,
    *,
    main_path: Path,
    join_key: str,
    length: int,
    mode: str,
) -> None:
    main_stat = main_path.stat()
    with h5py.File(path, "r") as h5_file:
        expected_attrs = {
            "status": "complete",
            "cache_key": join_key,
            "dataset": "xperience",
            "visual_frontend_mode": mode,
            "source_h5": str(main_path.resolve()),
            "length": length,
        }
        # YOLO depends only on immutable image locators and intentionally
        # tolerates later non-visual additions (for example text_embeds) to the
        # main H5.  GT-aug reads bbox arrays from the main file and therefore
        # keeps the strict whole-file fingerprint contract.
        if mode != "yolo":
            expected_attrs.update(
                {
                    "source_size": int(main_stat.st_size),
                    "source_mtime_ns": int(main_stat.st_mtime_ns),
                }
            )
        for key, expected in expected_attrs.items():
            if decode(h5_file.attrs.get(key, "")) != str(expected):
                raise RuntimeError(f"{mode} attr mismatch {key}")
        required_shapes = {
            "bbx_xys": (length, 2, 3),
            "f_imgseq": (length, 2, 1024),
            "mask/has_bbx_mask": (length, 2),
            "mask/has_f_imgseq_mask": (length, 2),
        }
        for key, shape in required_shapes.items():
            if key not in h5_file or tuple(h5_file[key].shape) != shape:
                actual = tuple(h5_file[key].shape) if key in h5_file else None
                raise RuntimeError(f"{mode} {key}={actual}, expected {shape}")
        if mode == "yolo" and "detector_meta/track_ids" not in h5_file:
            raise RuntimeError("yolo detector metadata missing")


def validate_native_depth(
    path: Path,
    *,
    main_path: Path,
    join_key: str,
    length: int,
    split: str,
) -> None:
    main_stat = main_path.stat()
    with h5py.File(path, "r") as h5_file:
        expected_attrs = {
            "status": "complete",
            "cache_key": join_key,
            "join_key": join_key,
            "dataset": "xperience",
            "split": split,
            "source_h5": str(main_path.resolve()),
            "source_size": int(main_stat.st_size),
            "source_mtime_ns": int(main_stat.st_mtime_ns),
            "source_length": length,
            "schema_version": "xperience_native_stereo_depth_scene_v1",
            "scene_source": "xperience_native_rectified_stereo_depth",
            "depth_backend": "released_native_stereo",
            "depth_unit": "meter",
            "depth_alignment": "rectified_stereo_left",
            "coordinate_space": "camera",
        }
        for key, expected in expected_attrs.items():
            if decode(h5_file.attrs.get(key, "")) != str(expected):
                raise RuntimeError(f"native_depth attr mismatch {key}")
        for key in (
            "first_img",
            "xyzmap",
            "K_depth",
            "native_depth_m",
            "native_depth_confidence",
            "native_depth_valid_mask",
        ):
            if key not in h5_file:
                raise RuntimeError(f"native_depth missing {key}")
        first = h5_file["first_img"]
        xyzmap = h5_file["xyzmap"]
        if first.ndim != 3 or first.shape[-1] != 3 or first.dtype != np.uint8:
            raise RuntimeError("native_depth invalid first_img")
        if xyzmap.shape != first.shape or xyzmap.dtype != np.float32:
            raise RuntimeError("native_depth invalid xyzmap")
        if (
            h5_file["native_depth_m"].shape != first.shape[:2]
            or h5_file["native_depth_m"].dtype != np.float32
        ):
            raise RuntimeError("native_depth invalid metric depth")
        if h5_file["K_depth"].shape != (3, 3):
            raise RuntimeError("native_depth invalid K_depth")
        if h5_file["condition_mask/has_scene_mask"].shape != (length,):
            raise RuntimeError("native_depth invalid scene mask")
        if not bool(h5_file.attrs.get("xyzmap_all_finite", False)):
            raise RuntimeError("native_depth finite audit missing")
        if not bool(h5_file.attrs.get("contains_native_depth", False)):
            raise RuntimeError("native_depth provenance flag missing")
        valid = np.asarray(h5_file["native_depth_valid_mask"], dtype=np.bool_)
        scene_mask = np.asarray(
            h5_file["condition_mask/has_scene_mask"], dtype=np.bool_
        )
        if not bool(valid.any()):
            raise RuntimeError("native_depth has no positive pixels")
        if not bool(scene_mask.all()):
            raise RuntimeError("native_depth scene mask is not fully available")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0,--num-shards)")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.progress_every <= 0:
        parser.error("--progress-every must be positive")
    args.root = args.root.expanduser().resolve()
    args.manifest = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else args.root / "manifests/xperience_actions.jsonl"
    )
    return args


def main() -> int:
    args = parse_args()
    rows = read_manifest(
        args.manifest,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit=args.limit,
    )
    counts = Counter()
    failures = []
    for index, row in enumerate(rows, start=1):
        join_key = str(row["join_key"])
        split = str(row["split"])
        main_path = args.root / str(row["output_relpath"])
        try:
            length, mano_frames = validate_main(main_path, row)
            validate_visual(
                args.root / f"sidecars/yolo/xperience/{split}/{join_key}.h5",
                main_path=main_path,
                join_key=join_key,
                length=length,
                mode="yolo",
            )
            validate_visual(
                args.root / f"sidecars/gt_aug/xperience/{split}/{join_key}.h5",
                main_path=main_path,
                join_key=join_key,
                length=length,
                mode="gt_aug",
            )
            validate_native_depth(
                args.root / f"sidecars/native_depth/xperience/{split}/{join_key}.h5",
                main_path=main_path,
                join_key=join_key,
                length=length,
                split=split,
            )
        except Exception as exc:
            counts["failures"] += 1
            if len(failures) < 1000:
                failures.append(
                    {"seq_idx": int(row["seq_idx"]), "join_key": join_key, "error": repr(exc)}
                )
            if args.fail_fast:
                raise
        else:
            counts["actions"] += 1
            counts["frames"] += length
            counts["mano_valid_frames"] += mano_frames
            counts[f"{split}_actions"] += 1
        if index % args.progress_every == 0:
            print(
                f"[validate {index}/{len(rows)}] ok={counts['actions']} "
                f"failures={counts['failures']}",
                flush=True,
            )
    result = {
        "selected": len(rows),
        **dict(counts),
        "failure_examples": failures,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
    }
    atomic_json(
        args.root
        / "manifests"
        / f"delivery_validation.shard_{args.shard_id:03d}_of_{args.num_shards:03d}.json",
        result,
    )
    print(json.dumps({**result, "failure_examples": len(failures)}, sort_keys=True))
    return 1 if counts["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
