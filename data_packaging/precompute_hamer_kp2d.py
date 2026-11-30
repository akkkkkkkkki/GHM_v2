"""Recover HaMeR's native pred_keypoints_2d from cached token_out features.

The result is mapped from HaMeR's normalized crop coordinates to full-image
pixels using the same bbox and flip convention as the HaMeR inference dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.hamer_cached_crops import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
)
from script.eval_metrics.hamer_tokenout import decode_token_out  # noqa: E402
from script.eval_metrics.hamer_tokenout import add_hamer_to_path  # noqa: E402


def load_decoder(checkpoint: Path, hamer_root: Path, device: torch.device):
    """Load the existing HaMeR readout and MANO weights, without its backbone."""
    add_hamer_to_path(hamer_root.resolve())
    import hamer.configs as hamer_configs
    from hamer.models.mano_wrapper import MANO

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root.resolve() / "_DATA")
    cfg = hamer_configs.get_config(str(checkpoint.parent.parent / "model_config.yaml"), update_cachedir=True)
    if int(cfg.MODEL.MANO_HEAD.get("IEF_ITERS", 1)) != 1:
        raise ValueError("Cached token reconstruction requires IEF_ITERS=1")
    if "BBOX_SHAPE" not in cfg.MODEL and cfg.MODEL.BACKBONE.TYPE == "vit":
        cfg.defrost()
        cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.freeze()
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except (RuntimeError, TypeError):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    head = torch.nn.Module()
    head.cfg = cfg
    head.joint_rep_type = cfg.MODEL.MANO_HEAD.get("JOINT_REP", "6d")
    for name in ("decpose", "decshape", "deccam"):
        weight = state[f"mano_head.{name}.weight"]
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
        layer.load_state_dict({"weight": weight, "bias": state[f"mano_head.{name}.bias"]})
        setattr(head, name, layer)
    for name in ("init_hand_pose", "init_betas", "init_cam"):
        head.register_buffer(name, state[f"mano_head.{name}"].clone())
    model = torch.nn.Module()
    model.cfg = cfg
    model.mano_head = head
    model.mano = MANO(**{key.lower(): value for key, value in dict(cfg.MANO).items()})
    model.checkpoint_path = str(checkpoint.resolve())
    return model.to(device).eval(), cfg


def decode_keypoints(
    features: torch.Tensor,
    bbox: torch.Tensor,
    feature_mask: torch.Tensor,
    model,
    *,
    rescale_factor: float,
    bbox_shape,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return (L,2,21,3): pixel x/y and binary prediction validity."""
    length = features.shape[0]
    if tuple(features.shape[1:]) != (2, 1024):
        raise ValueError(f"Invalid f_imgseq shape: {tuple(features.shape)}")
    if tuple(bbox.shape) != (length, 2, 3):
        raise ValueError(f"Invalid bbx_xys shape: {tuple(bbox.shape)}")
    if tuple(feature_mask.shape) != (length, 2):
        raise ValueError(f"Invalid feature mask shape: {tuple(feature_mask.shape)}")
    if batch_size <= 0 or rescale_factor <= 0:
        raise ValueError("batch_size and rescale_factor must be positive")

    output = torch.zeros(length, 2, 21, 3, dtype=torch.float32)
    valid = (
        feature_mask.bool()
        & torch.isfinite(features).all(dim=-1)
        & (features.abs().sum(dim=-1) > 0)
        & torch.isfinite(bbox).all(dim=-1)
        & (bbox[..., 2] > 0)
    )
    indices = valid.nonzero(as_tuple=False)
    from hamer.utils.geometry import perspective_projection

    for batch_indices in indices.split(batch_size):
        frame, hand = batch_indices.unbind(dim=1)
        tokens = features[frame, hand].to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            params, pred_cam, _ = decode_token_out(model, tokens)
            mano = model.mano(**{key: value.float() for key, value in params.items()}, pose2rot=False)
            side = hand.to(device=device, dtype=torch.float32) * 2 - 1
            box = bbox[frame, hand].to(device=device, dtype=torch.float32)
            aspect_expansion = 1.0
            if bbox_shape is not None:
                width, height = [float(value) for value in bbox_shape]
                aspect_expansion = max(1.0, height / width, width / height)
            box_size = box[:, 2] * float(rescale_factor) * aspect_expansion
            # Match HAMER.forward_step: its pred_keypoints_2d is in normalized
            # crop coordinates, with the left crop horizontally mirrored.
            image_size = float(model.cfg.MODEL.IMAGE_SIZE)
            focal = float(model.cfg.EXTRA.FOCAL_LENGTH)
            cam_t = torch.stack((
                pred_cam[:, 1], pred_cam[:, 2],
                2 * focal / (image_size * pred_cam[:, 0] + 1e-9),
            ), dim=-1)
            focal_normalized = torch.full(
                (tokens.shape[0], 2), focal / image_size,
                device=device, dtype=torch.float32,
            )
            crop_xy = perspective_projection(
                mano.joints.float(), translation=cam_t,
                focal_length=focal_normalized,
            )
            crop_xy[..., 0] *= side[:, None]
            xy = crop_xy * box_size[:, None, None] + box[:, None, :2]
            visible = (cam_t[:, 2, None] + mano.joints[..., 2] > 1e-6) & torch.isfinite(xy).all(dim=-1)
            xy = torch.where(visible[..., None], xy, 0).cpu()
            visible = visible.cpu()
        output[frame, hand, :, :2] = xy
        output[frame, hand, :, 2] = visible.float()
    return output


def process_file(visual_path: Path, output_path: Path, model,
                 bbox_shape, batch_size: int, device: torch.device, overwrite: bool) -> str:
    if output_path.is_file() and not overwrite:
        with h5py.File(output_path) as existing:
            if (str(existing.attrs.get("status", "")) == "complete"
                    and existing.attrs.get("kp2d_source") == "hamer_pred_keypoints_2d"
                    and existing.attrs.get("source_visual_h5") == str(visual_path.resolve())):
                return "reused"
    with h5py.File(visual_path) as source:
        if str(source.attrs.get("status", "")) != "complete":
            raise ValueError(f"Incomplete visual sidecar: {visual_path}")
        source_h5 = str(source.attrs.get("source_h5", ""))
        cache_key = str(source.attrs.get("cache_key", visual_path.stem))
        features = torch.from_numpy(source["f_imgseq"][...]).float()
        bbox = torch.from_numpy(source["bbx_xys"][...]).float()
        feature_mask = torch.from_numpy(source["mask/has_f_imgseq_mask"][...]).bool()
        bbox_mask = torch.from_numpy(source["mask/has_bbx_mask"][...]).bool()
        rescale_factor = float(source.attrs["hamer_rescale_factor"])
    kp2d = decode_keypoints(
        features, bbox, feature_mask & bbox_mask, model,
        rescale_factor=rescale_factor, bbox_shape=bbox_shape,
        batch_size=batch_size, device=device,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        with h5py.File(temp_path, "w") as output:
            output.create_dataset("kp2d", data=kp2d.numpy(), compression="gzip")
            output.attrs["status"] = "complete"
            output.attrs["schema_version"] = 2
            output.attrs["kp2d_source"] = "hamer_pred_keypoints_2d"
            output.attrs["coordinate_space"] = "full_image_pixels"
            output.attrs["normalization_applied"] = False
            output.attrs["hand_order"] = '["left", "right"]'
            output.attrs["cache_key"] = cache_key
            output.attrs["source_h5"] = source_h5
            output.attrs["source_visual_h5"] = str(visual_path.resolve())
            output.attrs["length"] = int(features.shape[0])
            output.attrs["hamer_rescale_factor"] = rescale_factor
            output.attrs["decoder_checkpoint"] = model.checkpoint_path
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--visual-dir", type=Path,
                        help="One dataset/split directory of HaMeR visual H5 sidecars")
    inputs.add_argument("--manifest", type=Path, help="JSONL jobs produced by prepare_hamer_kp2d_experiment.py")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Invalid shard index/count")
    if args.manifest is not None:
        jobs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    else:
        if args.output_dir is None:
            parser.error("--visual-dir requires --output-dir")
        jobs = [{"visual_path": str(path), "output_path": str(args.output_dir / path.name)}
                for path in sorted(args.visual_dir.glob("*.h5"))]
    jobs = jobs[args.shard_index::args.num_shards]
    if args.limit is not None:
        jobs = jobs[:args.limit]
    if not jobs:
        parser.error("No jobs selected")

    torch.set_num_threads(1)
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_decoder(args.checkpoint.resolve(), args.hamer_root, device)
    bbox_shape = cfg.MODEL.get("BBOX_SHAPE", None)
    counts = {"written": 0, "reused": 0, "failed": 0}
    errors = []
    for index, job in enumerate(jobs, 1):
        path = Path(job["visual_path"])
        try:
            status = process_file(
                path, Path(job["output_path"]),
                model, bbox_shape, args.batch_size, device, args.overwrite,
            )
            counts[status] += 1
        except Exception as exc:
            counts["failed"] += 1
            errors.append({"visual_path": str(path), "error": str(exc)})
            print(f"[kp2d] {path}: {type(exc).__name__}: {exc}", flush=True)
        if index % 100 == 0 or index == len(jobs):
            print(f"[kp2d] {index}/{len(jobs)} {counts}", flush=True)
    if args.manifest is not None:
        report = args.manifest.parent / f"result.shard_{args.shard_index:03d}.json"
        report.write_text(json.dumps({"counts": counts, "errors": errors}, indent=2) + "\n")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
