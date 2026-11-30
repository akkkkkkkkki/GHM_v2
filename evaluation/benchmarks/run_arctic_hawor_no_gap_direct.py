#!/usr/bin/env python3
"""Materialize HaWoR direct predictions for zero-target ARCTIC windows.

The fair HaWoR benchmark intentionally skips clips with no target frames.
Complete-sequence visualization still needs HaWoR's direct RGB-regression
trajectory on those clips.  This helper runs only that frontend and writes the
same final prediction schema without invoking the temporal infiller.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.eval_hawor_hot3d_infill_fair import (  # noqa: E402
    DEFAULT_HAWOR_ROOT,
    DEFAULT_IMAGE_ROOT,
    DEFAULT_RGB_OVERLAY,
    PREDICTION_SCHEMA,
    assert_manifest_row,
    base_paths,
    cache_is_current,
    code_fingerprint,
    geometry_from_world_parameters,
    prediction_identity,
    prediction_paths,
    run_frontend,
)
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    atomic_json,
    atomic_torch_save,
    sha256,
)
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.reconstruction_infill import load_pt  # noqa: E402
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    RawManoRuntime,
)
from script.eval_metrics.rgb_overlay import configure_rgb_overlay  # noqa: E402
from script.eval_metrics.run_hawor_infiller_from_base import (  # noqa: E402
    camera_to_world_parameters,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--rgb-overlay-root", type=Path, default=DEFAULT_RGB_OVERLAY)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-chunk-len", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for key in (
        "manifest", "output_root", "hawor_root", "image_root", "rgb_overlay_root"
    ):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
    )
    args.weight = (
        args.weight.expanduser().resolve()
        if args.weight is not None
        else args.hawor_root / "weights/hawor/checkpoints/infiller.pt"
    )
    args.shard_count = 1
    args.shard_index = 0
    return args


def materialize_prediction(
    args: argparse.Namespace,
    row: dict[str, Any],
    manifest_hash: str,
    fingerprint: str,
    runtime: RawManoRuntime,
    angle_axis_to_rotation_matrix: Any,
    cam2world_convert: Any,
) -> None:
    seq = str(row["seq"])
    base_path, _ = base_paths(args.output_root, seq)
    output_path, audit_path = prediction_paths(args.output_root, seq)
    identity = prediction_identity(args, row, manifest_hash, fingerprint, base_path)
    if not args.force and cache_is_current(output_path, audit_path, identity):
        print(f"[ARCTIC HaWoR no-gap] seq_{seq}: current", flush=True)
        return

    target, observed = assert_manifest_row(row)
    if bool(target.any()) or row.get("segments"):
        raise ValueError(f"seq_{seq} is not a zero-target window")
    sample = load_eval_sample(Path(row["source_h5"]))
    base = load_pt(base_path)
    if not torch.equal(torch.as_tensor(base["observed_mask"]).bool(), observed):
        raise RuntimeError(f"seq_{seq}: HaWoR direct observation mask drift")

    # These are the same released HaWoR conversion functions used by the fair
    # infiller adapter; no infiller call is needed when the target mask is empty.
    parameters, valid = camera_to_world_parameters(
        sample,
        base,
        angle_axis_to_rotation_matrix=angle_axis_to_rotation_matrix,
        cam2world_convert=cam2world_convert,
    )
    pred_joints_c0 = geometry_from_world_parameters(
        runtime, parameters, valid, sample
    )
    finite = torch.isfinite(pred_joints_c0).reshape(int(row["length"]), 2, -1).all(-1)
    payload = {
        "schema": PREDICTION_SCHEMA,
        "pred_joints_c0": pred_joints_c0,
        "valid": finite,
        "observed_mask": observed,
        "target_mask": target,
        "segment_windows": [],
        "skipped_segments": [],
        "protocol": (
            f"{row.get('observation_source', 'shared_yolo')} -> HaWoR RGB "
            "regressor; direct-only zero-target complete-sequence window"
        ),
    }
    atomic_torch_save(output_path, payload)
    atomic_json(audit_path, identity)
    print(
        f"[ARCTIC HaWoR no-gap] seq_{seq}: direct={int(finite.sum())}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    for path in (args.manifest, args.checkpoint, args.weight):
        if not path.is_file():
            raise FileNotFoundError(path)
    configure_rgb_overlay(args.rgb_overlay_root)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = [
        row for row in manifest["sequences"] if int(row["target_frames"]) == 0
    ]
    if not rows:
        print("[ARCTIC HaWoR no-gap] no zero-target windows", flush=True)
        return
    selected = {**manifest, "sequences": rows}
    manifest_hash = sha256(args.manifest)
    fingerprint = code_fingerprint()
    run_frontend(args, selected, manifest_hash, fingerprint)
    os.chdir(args.hawor_root)
    root = str(args.hawor_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from hawor.utils.rotation import angle_axis_to_rotation_matrix
    from lib.eval_utils.custom_utils import cam2world_convert

    runtime = RawManoRuntime(ROOT / "assets/mano_v1_2")
    for row in rows:
        materialize_prediction(
            args,
            row,
            manifest_hash,
            fingerprint,
            runtime,
            angle_axis_to_rotation_matrix,
            cam2world_convert,
        )


if __name__ == "__main__":
    main()
