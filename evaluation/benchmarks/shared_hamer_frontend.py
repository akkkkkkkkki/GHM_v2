from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.utils import numpy_compat  # noqa: E402,F401
from script.eval_metrics.h5_sample import (  # noqa: E402
    load_eval_sample,
    override_bbox_from_sample,
    prepare_image_paths,
)
from script.eval_metrics.hamer_cached_crops import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    add_hamer_to_path,
    cam_crop_to_full,
)
from script.eval_metrics.hawor_hot3d_sample import image_path_for_frame  # noqa: E402
from script.eval_metrics.model_metrics import maybe_squeeze_batch, to_tensor  # noqa: E402


SCHEMA_VERSION = 1


def xyxy_from_center_size(value: torch.Tensor) -> np.ndarray:
    cx, cy, size = [float(item) for item in value.tolist()]
    half = size / 2.0
    return np.asarray([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def recursive_to(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: recursive_to(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [recursive_to(item, device) for item in value]
    return value


def token_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, (tuple, list)):
        tensors = [item for item in value if isinstance(item, torch.Tensor)]
        if not tensors:
            raise TypeError("HaMeR transformer hook returned no tensor")
        value = tensors[0]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Unexpected HaMeR transformer output: {type(value)!r}")
    # Current HaMeR returns (N,1,1024) or (N,1024) for IEF_ITERS=1.
    while value.ndim > 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim == 3:
        value = value[:, -1]
    if value.ndim != 2 or value.shape[-1] != 1024:
        raise ValueError(f"Expected token_out (N,1024), got {tuple(value.shape)}")
    return value


def load_model(args: argparse.Namespace, device: torch.device):
    hamer_root = args.hamer_root.resolve()
    add_hamer_to_path(hamer_root)
    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    datasets_pkg = types.ModuleType("hamer.datasets")
    datasets_pkg.__path__ = [str(hamer_root / "hamer" / "datasets")]
    sys.modules.setdefault("hamer.datasets", datasets_pkg)
    from hamer.models import load_hamer

    # Feature extraction/evaluation never renders; keeping the renderer disabled
    # avoids requiring pyrender/OpenGL in the main genmo environment.
    model, cfg = load_hamer(str(args.checkpoint), init_renderer=False)
    return model.to(device).eval(), cfg


def run_stream(
    model: Any,
    model_cfg: Any,
    sample: dict[str, Any],
    image_root: Path,
    device: torch.device,
    batch_size: int,
    rescale_factor: float,
    frame_cache_dir: Path | None = None,
) -> dict[str, Any]:
    from hamer.datasets.vitdet_dataset import ViTDetDataset

    bbox = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(int(sample.get("length", bbox.shape[0])), bbox.shape[0])
    prepare_image_paths(sample, image_root, frame_cache_dir, length=length)
    bbox = bbox[:length]
    bbox_mask_value = sample.get("mask", {}).get("has_bbx_mask")
    bbox_mask = (
        maybe_squeeze_batch(to_tensor(bbox_mask_value, dtype=torch.bool), 2)
        if bbox_mask_value is not None
        else torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 1.0)
    )[:length]
    K = to_tensor(sample["K_fullimg"])
    if K.ndim == 2:
        K = K[None].expand(length, -1, -1)
    else:
        K = K[:length]

    f_imgseq = torch.zeros(length, 2, 1024, dtype=torch.float32)
    pred_vertices = torch.full((length, 2, 778, 3), float("nan"), dtype=torch.float32)
    pred_joints = torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)
    pred_transl = torch.full((length, 2, 3), float("nan"), dtype=torch.float32)
    pred_cam_crop = torch.full((length, 2, 3), float("nan"), dtype=torch.float32)
    prediction_mask = torch.zeros(length, 2, dtype=torch.bool)
    token_capture: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        token_capture.append(output)

    handle = model.mano_head.transformer.register_forward_hook(hook)
    try:
        for frame_idx in range(length):
            image_path = image_path_for_frame(sample, image_root, frame_idx)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            hand_indices = [idx for idx in (0, 1) if bool(bbox_mask[frame_idx, idx]) and bbox[frame_idx, idx, 2] > 1]
            if not hand_indices:
                continue
            boxes = np.stack([xyxy_from_center_size(bbox[frame_idx, idx]) for idx in hand_indices])
            right = np.asarray([float(idx == 1) for idx in hand_indices], dtype=np.float32)
            dataset = ViTDetDataset(model_cfg, image, boxes, right, rescale_factor=rescale_factor)
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            offset = 0
            for batch in loader:
                count = int(batch["img"].shape[0])
                batch = recursive_to(batch, device)
                token_capture.clear()
                with torch.no_grad():
                    output = model(batch)
                if len(token_capture) != 1:
                    raise RuntimeError(f"Expected one transformer hook call, got {len(token_capture)}")
                tokens = token_tensor(token_capture[0]).detach().cpu().float()
                pred_cam = output["pred_cam"].detach().float().clone()
                side = 2.0 * batch["right"].float() - 1.0
                pred_cam[:, 1] = side * pred_cam[:, 1]
                full_t = cam_crop_to_full(
                    pred_cam,
                    batch["box_center"].float(),
                    batch["box_size"].float(),
                    K[frame_idx][None].expand(count, -1, -1).to(device),
                ).detach().cpu()
                verts = output["pred_vertices"].detach().cpu().float()
                joints = output["pred_keypoints_3d"].detach().cpu().float()
                side_cpu = side.detach().cpu()
                verts[..., 0] *= side_cpu[:, None]
                joints[..., 0] *= side_cpu[:, None]
                verts += full_t[:, None]
                joints += full_t[:, None]
                for local_idx in range(count):
                    hand_idx = hand_indices[offset + local_idx]
                    f_imgseq[frame_idx, hand_idx] = tokens[local_idx]
                    pred_vertices[frame_idx, hand_idx] = verts[local_idx]
                    pred_joints[frame_idx, hand_idx] = joints[local_idx]
                    pred_transl[frame_idx, hand_idx] = full_t[local_idx]
                    pred_cam_crop[frame_idx, hand_idx] = pred_cam[local_idx].detach().cpu()
                    prediction_mask[frame_idx, hand_idx] = True
                offset += count
    finally:
        handle.remove()

    return {
        "f_imgseq": f_imgseq,
        "rgb_overlay_signature": sample.get("meta", {}).get("rgb_overlay_signature"),
        "has_f_imgseq_mask": prediction_mask.clone(),
        "has_bbx_mask": bbox_mask.cpu().bool(),
        "prediction_mask": prediction_mask,
        "prediction": {
            "pred_geom_c": {"joints": pred_joints, "verts": pred_vertices},
            "pred_cam": pred_cam_crop,
            "pred_transl": pred_transl,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HaMeR once and cache both predictions and token_out features.")
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--bbox-sample-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stream", choices=["detector", "gt"], required=True)
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument("--frame-cache-dir", type=Path)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    sample = load_eval_sample(args.source_h5.resolve())
    if args.bbox_sample_path is not None:
        sample = override_bbox_from_sample(sample, args.bbox_sample_path.resolve())
    model, cfg = load_model(args, device)
    payload = run_stream(
        model,
        cfg,
        sample,
        args.image_root.resolve(),
        device,
        args.batch_size,
        args.rescale_factor,
        frame_cache_dir=(
            args.frame_cache_dir.expanduser().resolve()
            if args.frame_cache_dir is not None
            else None
        ),
    )
    payload.update(
        {
            "schema_version": SCHEMA_VERSION,
            "stream": args.stream,
            "source_h5": str(args.source_h5.resolve()),
            "bbox_sample_path": str(args.bbox_sample_path.resolve()) if args.bbox_sample_path else None,
            "checkpoint": str(args.checkpoint.resolve()),
            "rescale_factor": float(args.rescale_factor),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if key not in {"f_imgseq", "has_f_imgseq_mask", "has_bbx_mask", "prediction_mask", "prediction"}
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[shared-hamer] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
