#!/usr/bin/env python3
"""Decode frozen ARCTIC HaMeR tokens into geometry for Dyn-HaMR inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    atomic_json,
    atomic_torch_save,
    mask_sha256,
    sha256,
)
from script.eval_metrics.hamer_cached_crops import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    cam_crop_to_full,
    expand_square_box_to_hamer_aspect,
)
from script.eval_metrics.hamer_tokenout import decode_token_out  # noqa: E402
from script.eval_metrics.reconstruction_infill import load_pt  # noqa: E402
from script.eval_metrics.shared_hamer_frontend import load_model  # noqa: E402


SCHEMA = "arctic_allgap_hamer_decoded_frontend_v1"


def row_observed(row: dict[str, Any]) -> torch.Tensor:
    value = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for side, name in enumerate(("left", "right")):
        indices = torch.as_tensor(row["observed_indices"][name], dtype=torch.long)
        if indices.numel():
            value[indices, side] = True
    if mask_sha256(value) != row["observed_mask_sha256"]:
        raise ValueError(f"seq_{row['seq']}: observed mask hash mismatch")
    return value


def identity(
    row: dict[str, Any], checkpoint: Path, manifest: Path
) -> dict[str, Any]:
    bbox = Path(row["bbox_overlay"]).resolve()
    return {
        "schema": SCHEMA,
        "manifest_sha256": sha256(manifest),
        "seq": str(row["seq"]),
        "observed_mask_sha256": row["observed_mask_sha256"],
        "bbox_overlay": str(bbox),
        "bbox_size": bbox.stat().st_size,
        "bbox_mtime_ns": bbox.stat().st_mtime_ns,
        "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "rescale_factor": 2.0,
        "adapter_sha256": sha256(Path(__file__).resolve()),
    }


def decode_row(
    row: dict[str, Any],
    *,
    model: Any,
    model_cfg: Any,
    checkpoint: Path,
    manifest: Path,
    device: torch.device,
    batch_size: int,
    force: bool,
) -> None:
    path = Path(row["frontend"]).resolve()
    audit_path = path.with_name("hamer_decode_audit.json")
    expected = identity(row, checkpoint, manifest)
    if not force and audit_path.is_file():
        try:
            if json.loads(audit_path.read_text(encoding="utf-8")) == expected:
                payload = load_pt(path)
                if payload.get("decoded_schema") == SCHEMA:
                    print(f"[ARCTIC HaMeR decode] seq_{row['seq']}: current")
                    return
        except (OSError, json.JSONDecodeError):
            pass

    payload = load_pt(path)
    sample = load_pt(Path(row["bbox_overlay"]))
    observed = row_observed(row)
    length = int(row["length"])
    feature = torch.as_tensor(payload["f_imgseq"]).float()[:length]
    boxes = torch.as_tensor(sample["bbx_xys"]).float()[:length]
    intrinsics = torch.as_tensor(sample["K_fullimg"]).float()
    if intrinsics.ndim == 2:
        intrinsics = intrinsics[None].expand(length, -1, -1)
    else:
        intrinsics = intrinsics[:length]
    usable = (
        observed
        & torch.isfinite(feature).all(-1)
        & (feature.abs().sum(-1) > 0)
        & torch.isfinite(boxes).all(-1)
        & (boxes[..., 2] > 0)
    )
    if not torch.equal(usable, observed):
        missing = torch.nonzero(observed & ~usable).tolist()
        raise RuntimeError(f"seq_{row['seq']}: invalid observed tokens {missing[:20]}")

    vertices = torch.full((length, 2, 778, 3), float("nan"))
    joints = torch.full((length, 2, 21, 3), float("nan"))
    translation = torch.full((length, 2, 3), float("nan"))
    crop_camera = torch.full((length, 2, 3), float("nan"))
    slots = torch.nonzero(observed, as_tuple=False)
    bbox_shape = model_cfg.MODEL.get("BBOX_SHAPE", None)
    for start in range(0, slots.shape[0], batch_size):
        batch = slots[start : start + batch_size]
        frames = batch[:, 0]
        sides = batch[:, 1]
        with torch.no_grad():
            params, pred_cam, _iters = decode_token_out(
                model, feature[frames, sides].to(device)
            )
            mano = model.mano(
                **{key: value.float() for key, value in params.items()},
                pose2rot=False,
            )
        pred_cam = pred_cam.clone()
        multiplier = 2.0 * sides.to(device=device, dtype=torch.float32) - 1.0
        pred_cam[:, 1] *= multiplier
        sizes = torch.stack(
            [
                expand_square_box_to_hamer_aspect(
                    size, 2.0, bbox_shape
                )
                for size in boxes[frames, sides, 2].to(device)
            ]
        )
        full_translation = cam_crop_to_full(
            pred_cam,
            boxes[frames, sides, :2].to(device),
            sizes,
            intrinsics[frames].to(device),
        ).detach().cpu()
        batch_vertices = mano.vertices.detach().cpu().float()
        batch_joints = mano.joints.detach().cpu().float()
        multiplier = multiplier.detach().cpu()
        batch_vertices[..., 0] *= multiplier[:, None]
        batch_joints[..., 0] *= multiplier[:, None]
        batch_vertices += full_translation[:, None]
        batch_joints += full_translation[:, None]
        vertices[frames, sides] = batch_vertices
        joints[frames, sides] = batch_joints
        translation[frames, sides] = full_translation
        crop_camera[frames, sides] = pred_cam.detach().cpu()

    payload.update(
        {
            "decoded_schema": SCHEMA,
            "checkpoint": str(checkpoint),
            "rescale_factor": 2.0,
            "prediction_mask": observed.clone(),
            "prediction": {
                "pred_geom_c": {"joints": joints, "verts": vertices},
                "pred_cam": crop_camera,
                "pred_transl": translation,
            },
        }
    )
    atomic_torch_save(path, payload)
    atomic_json(audit_path, expected)
    print(
        f"[ARCTIC HaMeR decode] seq_{row['seq']}: "
        f"observed={int(observed.sum())}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in ("manifest", "hamer_root", "checkpoint"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = list(manifest["sequences"])
    if args.seq:
        wanted = {str(value).removeprefix("seq_") for value in args.seq}
        rows = [row for row in rows if str(row["seq"]) in wanted]
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, shard-count)")
    rows = [
        row
        for index, row in enumerate(rows)
        if index % args.shard_count == args.shard_index
    ]
    if not rows:
        print(f"[ARCTIC HaMeR decode] shard {args.shard_index}: no rows")
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, cfg = load_model(args, device)
    for row in rows:
        decode_row(
            row,
            model=model,
            model_cfg=cfg,
            checkpoint=args.checkpoint,
            manifest=args.manifest,
            device=device,
            batch_size=args.batch_size,
            force=args.force,
        )


if __name__ == "__main__":
    main()
