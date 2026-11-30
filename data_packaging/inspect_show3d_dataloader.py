#!/usr/bin/env python3
"""Audit and visualize the exact SHOW3D training dataloader payload.

This entry point deliberately goes through the experiment's ``HandDataset``
and ``collate_by_length`` path.  It therefore sees text/reconstruction routing,
the selected YOLO or GT-aug sidecar, mask normalization, and scene collation in
the same form as training.  For every selected sample it writes:

* an interactive Rerun recording with RGB, bbox, 2D/3D joints, and errors;
* a compact PNG contact sheet for quick inspection;
* recursive pre/post-collate field summaries and machine-readable checks.

Run this script in the project's ``genmo`` environment.
"""

from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


HAND_NAMES = ("left", "right")
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

# BGR colors used in the PNG overlay.
LEFT_BGR = (230, 205, 45)
RIGHT_BGR = (70, 145, 245)
TIGHT_BGR = (70, 220, 90)
PACKAGED_BGR = (255, 180, 40)
CONDITIONING_BGR = (210, 70, 225)
REPROJECTED_BGR = (245, 245, 245)

# RGBA equivalents used by Rerun.
LEFT_RGBA = (45, 205, 230, 255)
RIGHT_RGBA = (245, 145, 70, 255)
TIGHT_RGBA = (90, 220, 70, 255)
PACKAGED_RGBA = (40, 180, 255, 255)
CONDITIONING_RGBA = (225, 70, 210, 255)
REPROJECTED_RGBA = (245, 245, 245, 255)
FROM_WORLD_RGBA = (185, 185, 185, 255)

KNOWN_COORD_STATES = {"with_coord", "without_coord", "unknown"}
SHOW3D_REQUIRED_SEQUENCE_SHAPES = {
    "joints_3d_c": (2, 21, 3),
    "joints_3d_w": (2, 21, 3),
    "kp2d": (2, 21, 2),
    "joint_confidence": (2, 21),
    "bbx_xys": (2, 3),
    "bbx_tight_xys": (2, 3),
    "f_imgseq": (2, 1024),
    "T_w2c": (4, 4),
    "T_w2c_raw": (4, 4),
}


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    metrics: dict[str, Any] | None = None


@dataclass
class RawDisplayData:
    image_paths: list[str]
    packaged_bbx_xys: Any
    packaged_bbox_valid: Any
    wrapped_string_fields: dict[str, int]
    raw_text_options: list[str]
    raw_coord_states: list[str]


class CapturingSubset:
    """Small map-style dataset that retains exactly what DataLoader fetched."""

    def __init__(self, base_dataset: Any, indices: list[int]) -> None:
        self.base_dataset = base_dataset
        self.indices = indices
        self.captured: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.base_dataset[self.indices[index]]
        self.captured.append(sample)
        return sample


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect SHOW3D through the exact experiment HandDataset and "
            "training collate path."
        )
    )
    parser.add_argument(
        "--exp",
        default="mix50_direct_mano0_show3d",
        help="Experiment name under conf/experiment, or a yaml path.",
    )
    parser.add_argument(
        "--source-name",
        action="append",
        default=[],
        help=(
            "Exact train source name to inspect. Repeat as needed. By default, "
            "all SHOW3D train sources in the experiment are inspected."
        ),
    )
    parser.add_argument(
        "--visual-source",
        default="configured",
        help=(
            "Force one configured visual_condition choice (for example yolo or "
            "gt_aug). 'configured' preserves stochastic experiment sampling."
        ),
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        action="append",
        default=[],
        help="Dataset index to inspect. Repeat for a multi-sample collated batch.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=12,
        help="Maximum uniformly sampled frames logged to each Rerun recording.",
    )
    parser.add_argument(
        "--montage-frames",
        type=int,
        default=6,
        help="Maximum uniformly sampled frames in each PNG contact sheet.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=88,
        help="JPEG quality for RGB frames stored in Rerun.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "debug_vis" / "show3d_dataloader",
    )
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Spawn a Rerun viewer while also saving the .rrd file.",
    )
    parser.add_argument(
        "--no-rerun",
        action="store_true",
        help="Write JSON/Markdown/PNG only.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit nonzero when any audit check is FAIL.",
    )
    args = parser.parse_args(argv)

    if any(index < 0 for index in args.sample_index):
        parser.error("--sample-index must be non-negative")
    if args.max_frames == 0:
        parser.error("--max-frames must be positive or negative for all frames")
    if args.montage_frames < 1:
        parser.error("--montage-frames must be >= 1")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")
    args.sample_index = args.sample_index or [0]
    return args


def import_runtime() -> tuple[Any, Any, Any, Any]:
    missing: list[str] = []
    modules: dict[str, Any] = {}
    for import_name, package_name in (
        ("cv2", "opencv-python"),
        ("h5py", "h5py"),
        ("numpy", "numpy"),
        ("torch", "torch"),
    ):
        try:
            modules[import_name] = __import__(import_name)
        except ImportError:
            missing.append(package_name)
    if missing:
        raise RuntimeError(
            "Missing runtime dependencies: "
            + ", ".join(missing)
            + ". Run inside the project's genmo environment."
        )
    return modules["cv2"], modules["h5py"], modules["numpy"], modules["torch"]


def import_rerun() -> Any:
    try:
        import rerun as rr
    except ImportError as exc:
        raise RuntimeError(
            "rerun-sdk is not installed; pass --no-rerun or use the genmo environment"
        ) from exc
    return rr


def build_experiment_cfg(exp: str) -> Any:
    from hydra import compose, initialize_config_dir
    from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config

    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        cfg = compose(config_name="config")
    cfg = maybe_merge_local_config(cfg)
    return maybe_merge_experiment_config(cfg, exp)


def choose_show3d_sources(cfg: Any, requested_names: list[str]) -> list[Any]:
    from script.train_minimal import resolve_train_sources

    all_sources = resolve_train_sources(cfg)
    if requested_names:
        by_name = {str(source.name): source for source in all_sources}
        missing = [name for name in requested_names if name not in by_name]
        if missing:
            raise KeyError(
                f"Unknown --source-name values {missing}; configured names are "
                f"{sorted(by_name)}"
            )
        sources = [by_name[name] for name in requested_names]
    else:
        sources = [
            source
            for source in all_sources
            if "show3d" in str(source.name).lower()
            or "show3d" in str(source.data_dir).lower()
        ]
    if not sources:
        raise RuntimeError(f"Experiment {cfg} has no SHOW3D train source")
    return sources


def forced_visual_condition(config: Any, visual_source: str) -> Any:
    if visual_source == "configured":
        return config
    if config is None:
        raise KeyError(
            f"Cannot force visual source {visual_source!r}: source has no visual_condition"
        )
    config = copy.deepcopy(config)
    raw_choices = list(config.get("choices", []))
    selected = [choice for choice in raw_choices if str(choice.get("name")) == visual_source]
    if not selected:
        names = [str(choice.get("name")) for choice in raw_choices]
        raise KeyError(
            f"Visual source {visual_source!r} is not configured; choices={names}"
        )
    choice = dict(selected[0])
    choice["probability"] = 1.0
    config["choices"] = [choice]
    return config


def build_source_dataset(cfg: Any, source: Any, visual_source: str) -> Any:
    from script.train_minimal import build_hand_dataset, resolve_text_stripped_prob

    text_prob = source.text_stripped_prob
    if text_prob is None:
        text_prob = resolve_text_stripped_prob(cfg, source.name, source.data_dir)
    return build_hand_dataset(
        data_dir=source.data_dir,
        dataset_name=source.name,
        cfg=cfg,
        max_frames=source.max_frames,
        text_stripped_prob=text_prob,
        force_no_text=source.force_no_text,
        sliding_window=source.sliding_window,
        external_imgseq_root=source.external_imgseq_root,
        external_imgseq_mode=source.external_imgseq_mode,
        external_imgseq_required=source.external_imgseq_required,
        visual_condition=forced_visual_condition(
            source.visual_condition,
            visual_source,
        ),
    )


def source_text_probability(cfg: Any, source: Any) -> float | None:
    from script.train_minimal import resolve_text_stripped_prob

    if source.text_stripped_prob is not None:
        return float(source.text_stripped_prob)
    return resolve_text_stripped_prob(cfg, source.name, source.data_dir)


def dataset_index_cache_key(source: Any, visual_source: str) -> str | None:
    """Key compatible HandDataset instances that share read-only sidecar indices.

    Route-only values such as dataset_name, text probability, and force_no_text
    are intentionally excluded: they are reset on the shallow copy below.
    Sliding-window datasets are not reused because their window inventory is
    built during initialization.
    """
    if source.sliding_window is not None:
        return None
    payload = {
        "data_dir": str(Path(source.data_dir).expanduser().resolve()),
        "max_frames": source.max_frames,
        "external_imgseq_root": (
            str(Path(source.external_imgseq_root).expanduser().resolve())
            if source.external_imgseq_root is not None
            else None
        ),
        "external_imgseq_mode": source.external_imgseq_mode,
        "external_imgseq_required": bool(source.external_imgseq_required),
        "visual_condition": forced_visual_condition(
            source.visual_condition,
            visual_source,
        ),
    }
    return json.dumps(json_safe(payload), sort_keys=True, ensure_ascii=False)


def clone_dataset_for_route(template: Any, cfg: Any, source: Any) -> Any:
    """Reuse immutable file/sidecar indices while preserving route behavior."""
    dataset = copy.copy(template)
    dataset.dataset_name = str(source.name)
    dataset.max_frames = int(source.max_frames) if source.max_frames is not None else None
    dataset.text_stripped_prob = source_text_probability(cfg, source)
    dataset.force_no_text = bool(source.force_no_text)
    return dataset


def load_actual_batch(
    cfg: Any,
    dataset: Any,
    indices: list[int],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch through torch DataLoader and the same collate used by training."""
    import torch
    from torch.utils.data import DataLoader
    from dataset.batching import collate_by_length

    invalid = [index for index in indices if index >= len(dataset)]
    if invalid:
        raise IndexError(
            f"sample indices {invalid} outside dataset length {len(dataset)}"
        )

    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    resize_short_side = cfg.model.pipeline.scene_encoder.get("resize_short_side")
    patch_size = int(cfg.model.pipeline.scene_encoder.get("patch_size", 14))
    keep_xyzmap = bool(
        float(cfg.model.pipeline.args.weights.get("touch", 0.0)) > 0.0
    )
    collate_fn = partial(
        collate_by_length,
        scene_resize_short_side=resize_short_side,
        scene_patch_size=patch_size,
        keep_original_image_keys=False,
        keep_original_xyzmap=keep_xyzmap,
    )
    capture = CapturingSubset(dataset, indices)
    loader = DataLoader(
        capture,
        batch_size=len(indices),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn,
    )
    batch = next(iter(loader))
    if len(capture.captured) != len(indices):
        raise RuntimeError(
            f"DataLoader captured {len(capture.captured)} samples, expected {len(indices)}"
        )
    return capture.captured, batch


def _decode_text_once(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def unwrap_stringified_bytes(value: Any) -> tuple[str, bool]:
    """Decode both normal H5 bytes and legacy strings such as ``b'path'``."""
    text = _decode_text_once(value)
    wrapped = False
    for _ in range(2):
        if len(text) < 3 or text[0] != "b" or text[1] not in {"'", '"'}:
            break
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            break
        if not isinstance(parsed, bytes):
            break
        text = parsed.decode("utf-8", errors="replace")
        wrapped = True
    return text, wrapped


def _as_flat_values(value: Any) -> list[Any]:
    if hasattr(value, "reshape") and hasattr(value, "tolist"):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def load_raw_display_data(path: Path, h5py: Any, np: Any) -> RawDisplayData:
    wrapped_counts: dict[str, int] = {}

    def decode_array(dataset: Any, name: str) -> list[str]:
        values = _as_flat_values(dataset[()])
        decoded: list[str] = []
        count = 0
        for value in values:
            text, wrapped = unwrap_stringified_bytes(value)
            decoded.append(text)
            count += int(wrapped)
        if count:
            wrapped_counts[name] = count
        return decoded

    with h5py.File(path, "r") as h5_file:
        image_paths = decode_array(h5_file["image_paths"], "image_paths")
        text_options = (
            decode_array(h5_file["text_options"], "text_options")
            if "text_options" in h5_file
            else []
        )
        coord_states = (
            decode_array(
                h5_file["text_option_coord_state"],
                "text_option_coord_state",
            )
            if "text_option_coord_state" in h5_file
            else []
        )
        packaged_bbx = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        if "mask/has_bbx_mask" in h5_file:
            packaged_bbox_valid = np.asarray(
                h5_file["mask/has_bbx_mask"],
                dtype=bool,
            )
        else:
            packaged_bbox_valid = (
                np.isfinite(packaged_bbx).all(axis=-1)
                & (packaged_bbx[..., 2] > 0)
            )
    return RawDisplayData(
        image_paths=image_paths,
        packaged_bbx_xys=packaged_bbx,
        packaged_bbox_valid=packaged_bbox_valid,
        wrapped_string_fields=wrapped_counts,
        raw_text_options=text_options,
        raw_coord_states=coord_states,
    )


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    return repr(value)


def summarize_tensor(value: Any, torch: Any) -> dict[str, Any]:
    tensor = value.detach().cpu()
    result: dict[str, Any] = {
        "kind": "tensor",
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "numel": int(tensor.numel()),
    }
    if tensor.numel() == 0:
        result["empty"] = True
        return result
    if tensor.dtype == torch.bool:
        true_count = int(tensor.sum().item())
        result.update(
            true_count=true_count,
            true_ratio=true_count / tensor.numel(),
        )
        return result
    if tensor.is_complex():
        result["numeric_summary"] = "complex tensor omitted"
        return result
    if tensor.is_floating_point():
        finite = torch.isfinite(tensor)
        finite_count = int(finite.sum().item())
        result.update(
            finite_count=finite_count,
            finite_ratio=finite_count / tensor.numel(),
        )
        values = tensor[finite]
    else:
        values = tensor
    if values.numel():
        float_values = values.to(dtype=torch.float64)
        result.update(
            min=float(float_values.min().item()),
            max=float(float_values.max().item()),
            mean=float(float_values.mean().item()),
            std=float(float_values.std(unbiased=False).item()),
            zero_ratio=float((values == 0).sum().item()) / values.numel(),
        )
    return result


def flatten_field_summaries(
    value: Any,
    torch: Any,
    prefix: str = "",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if prefix:
            rows.append({"field": prefix, "kind": "mapping", "size": len(value)})
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_field_summaries(value[key], torch, child))
        return rows
    if torch.is_tensor(value):
        return [{"field": prefix, **summarize_tensor(value, torch)}]
    if isinstance(value, (list, tuple)):
        preview = [json_safe(item) for item in list(value)[:3]]
        return [
            {
                "field": prefix,
                "kind": type(value).__name__,
                "length": len(value),
                "preview": preview,
            }
        ]
    rows.append(
        {
            "field": prefix,
            "kind": type(value).__name__,
            "value": json_safe(value),
        }
    )
    return rows


def _percentiles(values: Any, torch: Any) -> dict[str, float]:
    values = values.detach().float().reshape(-1)
    if not values.numel():
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(values.mean().item()),
        "p50": float(torch.quantile(values, 0.50).item()),
        "p95": float(torch.quantile(values, 0.95).item()),
        "max": float(values.max().item()),
    }


def audit_sample(
    sample: dict[str, Any],
    raw: RawDisplayData,
    source: Any,
    torch: Any,
) -> tuple[list[CheckResult], dict[str, Any]]:
    checks: list[CheckResult] = []
    metrics: dict[str, Any] = {}

    def add(
        name: str,
        status: str,
        detail: str,
        values: dict[str, Any] | None = None,
    ) -> None:
        checks.append(CheckResult(name, status, detail, values))

    length = int(sample.get("length", -1))
    shape_errors = []
    for key, trailing_shape in SHOW3D_REQUIRED_SEQUENCE_SHAPES.items():
        value = sample.get(key)
        expected = (length, *trailing_shape)
        if not torch.is_tensor(value) or tuple(value.shape) != expected:
            shape_errors.append(
                f"{key}={getattr(value, 'shape', type(value).__name__)}, expected={expected}"
            )
    for key, expected in (("K_fullimg", (3, 3)), ("K_depth", (3, 3))):
        value = sample.get(key)
        if not torch.is_tensor(value) or tuple(value.shape) != expected:
            shape_errors.append(
                f"{key}={getattr(value, 'shape', type(value).__name__)}, expected={expected}"
            )
    add(
        "required_shapes",
        "PASS" if not shape_errors else "FAIL",
        "All core time-major fields match SHOW3D model shapes."
        if not shape_errors
        else "; ".join(shape_errors),
    )

    finite_errors = []
    for key in (
        "joints_3d_c",
        "joints_3d_w",
        "kp2d",
        "joint_confidence",
        "bbx_xys",
        "f_imgseq",
        "T_w2c",
        "T_w2c_raw",
        "K_fullimg",
    ):
        value = sample.get(key)
        if torch.is_tensor(value) and value.is_floating_point():
            finite_ratio = float(torch.isfinite(value).float().mean().item())
            if finite_ratio != 1.0:
                finite_errors.append(f"{key} finite={finite_ratio:.6f}")
    add(
        "finite_values",
        "PASS" if not finite_errors else "FAIL",
        "All model numeric inputs are finite."
        if not finite_errors
        else "; ".join(finite_errors),
    )

    mask = sample.get("mask", {})
    hand_valid = mask.get("hand_valid_mask")
    joint_valid = mask.get("joint_valid_mask")
    bbox_valid = mask.get("has_bbx_mask")
    feature_valid = mask.get("has_f_imgseq_mask")
    expected_mask_shapes = {
        "hand_valid_mask": (length, 2),
        "joint_valid_mask": (length, 2, 21),
        "has_bbx_mask": (length, 2),
        "has_f_imgseq_mask": (length, 2),
    }
    mask_errors = []
    for key, expected in expected_mask_shapes.items():
        value = mask.get(key)
        if not torch.is_tensor(value) or tuple(value.shape) != expected or value.dtype != torch.bool:
            mask_errors.append(
                f"{key}={getattr(value, 'shape', type(value).__name__)}/{getattr(value, 'dtype', None)}"
            )
    add(
        "mask_shapes",
        "PASS" if not mask_errors else "FAIL",
        "All sequence masks are bool and time/hand aligned."
        if not mask_errors
        else "; ".join(mask_errors),
    )

    if torch.is_tensor(joint_valid) and torch.is_tensor(hand_valid):
        leaks = joint_valid & ~hand_valid[..., None]
        low_conf = joint_valid & (sample["joint_confidence"] < 0.2)
        missing_joint_count = int(joint_valid[..., 1].sum().item())
        ok = not bool(leaks.any()) and not bool(low_conf.any()) and missing_joint_count == 0
        add(
            "joint_mask_semantics",
            "PASS" if ok else "FAIL",
            (
                "joint_valid is gated by hand_valid/confidence; interpolated joint 1 "
                "is excluded from supervision."
                if ok
                else "joint mask leaks outside hand/confidence validity or supervises missing joint 1"
            ),
            {
                "valid_joint_count": int(joint_valid.sum().item()),
                "valid_hand_frames": int(hand_valid.sum().item()),
                "leak_count": int(leaks.sum().item()),
                "low_confidence_leak_count": int(low_conf.sum().item()),
                "missing_joint_1_valid_count": missing_joint_count,
            },
        )

    if all(torch.is_tensor(sample.get(key)) for key in ("joints_3d_w", "joints_3d_c", "T_w2c_raw")):
        T_raw = sample["T_w2c_raw"].float()
        joints_w = sample["joints_3d_w"].float()
        joints_c = sample["joints_3d_c"].float()
        from_world = torch.einsum(
            "fij,fhkj->fhki", T_raw[:, :3, :3], joints_w
        ) + T_raw[:, None, None, :3, 3]
        w2c_l2 = torch.linalg.vector_norm(from_world - joints_c, dim=-1)
        valid = joint_valid if torch.is_tensor(joint_valid) else torch.ones_like(w2c_l2, dtype=torch.bool)
        w2c_stats = _percentiles(w2c_l2[valid], torch)
        metrics["world_to_camera_joint_l2_m"] = w2c_stats
        w2c_status = "PASS" if w2c_stats["max"] < 1e-5 else ("WARN" if w2c_stats["max"] < 1e-3 else "FAIL")
        add(
            "world_to_camera_consistency",
            w2c_status,
            "T_w2c_raw @ joints_3d_w agrees with joints_3d_c on supervised joints.",
            w2c_stats,
        )

        rotations = T_raw[:, :3, :3]
        eye = torch.eye(3, dtype=rotations.dtype)
        ortho_error = float(
            (rotations.transpose(-1, -2) @ rotations - eye).abs().max().item()
        )
        det = torch.linalg.det(rotations)
        bottom_error = float(
            (T_raw[:, 3] - T_raw.new_tensor([0.0, 0.0, 0.0, 1.0])).abs().max().item()
        )
        rotation_values = {
            "orthonormal_max_abs": ortho_error,
            "det_min": float(det.min().item()),
            "det_max": float(det.max().item()),
            "bottom_row_max_abs": bottom_error,
        }
        metrics["extrinsics"] = rotation_values
        rotation_ok = (
            ortho_error < 1e-4
            and bottom_error < 1e-6
            and bool(((det - 1.0).abs() < 1e-4).all())
        )
        add(
            "extrinsic_rigidity",
            "PASS" if rotation_ok else "FAIL",
            "T_w2c_raw rotations are proper SO(3) transforms."
            if rotation_ok
            else "T_w2c_raw contains a non-rigid or malformed transform.",
            rotation_values,
        )

    if all(torch.is_tensor(sample.get(key)) for key in ("joints_3d_c", "kp2d", "K_fullimg")):
        points = sample["joints_3d_c"].float()
        K = sample["K_fullimg"].float()
        z = points[..., 2]
        positive = z > 1e-6
        uv = torch.empty_like(points[..., :2])
        uv[..., 0] = K[0, 0] * points[..., 0] / z.clamp_min(1e-6) + K[0, 2]
        uv[..., 1] = K[1, 1] * points[..., 1] / z.clamp_min(1e-6) + K[1, 2]
        valid = positive
        if torch.is_tensor(joint_valid):
            valid = valid & joint_valid
        reproj_l2 = torch.linalg.vector_norm(uv - sample["kp2d"].float(), dim=-1)
        reproj_stats = _percentiles(reproj_l2[valid], torch)
        metrics["reprojection_l2_px"] = reproj_stats
        reproj_status = "PASS" if reproj_stats["max"] < 0.05 else ("WARN" if reproj_stats["p95"] < 2.0 else "FAIL")
        add(
            "joint_reprojection",
            reproj_status,
            "K_fullimg projects joints_3d_c onto stored kp2d.",
            reproj_stats,
        )

        valid_depths = z[valid]
        depth_values = {
            "min_m": float(valid_depths.min().item()) if valid_depths.numel() else 0.0,
            "median_m": float(valid_depths.median().item()) if valid_depths.numel() else 0.0,
            "max_m": float(valid_depths.max().item()) if valid_depths.numel() else 0.0,
            "nonpositive_valid_count": int((~positive & (joint_valid if torch.is_tensor(joint_valid) else True)).sum().item()),
        }
        add(
            "camera_depth",
            "PASS" if depth_values["nonpositive_valid_count"] == 0 else "FAIL",
            "All supervised camera-space joints have positive depth.",
            depth_values,
        )

    K = sample.get("K_fullimg")
    width = int(sample.get("image_width", sample.get("meta", {}).get("image_width", 0)))
    height = int(sample.get("image_height", sample.get("meta", {}).get("image_height", 0)))
    if torch.is_tensor(K):
        plausible = (
            float(K[0, 0]) > 0
            and float(K[1, 1]) > 0
            and (width <= 0 or 0 <= float(K[0, 2]) <= width)
            and (height <= 0 or 0 <= float(K[1, 2]) <= height)
        )
        add(
            "intrinsics",
            "PASS" if plausible else "FAIL",
            "Focal lengths are positive and principal point lies in the full image.",
            {
                "fx": float(K[0, 0]),
                "fy": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "image_width": width,
                "image_height": height,
            },
        )

    bbx = sample.get("bbx_xys")
    if torch.is_tensor(bbx) and torch.is_tensor(bbox_valid):
        finite_positive = torch.isfinite(bbx).all(dim=-1) & (bbx[..., 2] > 0)
        mask_leaks = bbox_valid & ~finite_positive
        reasonable = bbox_valid & (
            (bbx[..., 2] > max(width, height, 1) * 4)
            | (bbx[..., 0] < -max(width, 1))
            | (bbx[..., 0] > max(width, 1) * 2)
            | (bbx[..., 1] < -max(height, 1))
            | (bbx[..., 1] > max(height, 1) * 2)
        )
        bbox_values = {
            "valid_count": int(bbox_valid.sum().item()),
            "hand_valid_count": int(hand_valid.sum().item()) if torch.is_tensor(hand_valid) else None,
            "valid_over_hand_valid": (
                float(bbox_valid.sum().item()) / max(int(hand_valid.sum().item()), 1)
                if torch.is_tensor(hand_valid)
                else None
            ),
            "mask_nonfinite_or_nonpositive_count": int(mask_leaks.sum().item()),
            "extreme_valid_count": int(reasonable.sum().item()),
            "side_min_px": float(bbx[..., 2][bbox_valid].min().item()) if bbox_valid.any() else 0.0,
            "side_max_px": float(bbx[..., 2][bbox_valid].max().item()) if bbox_valid.any() else 0.0,
        }
        bbox_ok = bbox_values["mask_nonfinite_or_nonpositive_count"] == 0 and bbox_values["extreme_valid_count"] == 0
        add(
            "conditioning_bbox",
            "PASS" if bbox_ok else "FAIL",
            "The actual post-sidecar bbx_xys is finite, positive, and plausible wherever masked valid.",
            bbox_values,
        )
        coverage = bbox_values["valid_over_hand_valid"]
        if bbox_values["hand_valid_count"] == 0:
            coverage_status = "WARN"
        elif coverage == 0.0:
            coverage_status = "FAIL"
        elif coverage < 0.75:
            coverage_status = "WARN"
        else:
            coverage_status = "PASS"
        add(
            "visual_condition_coverage",
            coverage_status,
            (
                "At least 75% of hand-valid frames retain bbox/f_imgseq conditioning."
                if coverage_status == "PASS"
                else "Condition tensors are correctly masked, but this window has low usable visual-conditioning coverage."
            ),
            {
                "condition_valid_count": bbox_values["valid_count"],
                "hand_valid_count": bbox_values["hand_valid_count"],
                "coverage": coverage,
                "warning_threshold": 0.75,
            },
        )

    features = sample.get("f_imgseq")
    if torch.is_tensor(features) and torch.is_tensor(feature_valid):
        nonzero = features.abs().sum(dim=-1) > 0
        finite = torch.isfinite(features).all(dim=-1)
        invalid_mask_count = int((feature_valid & ~(nonzero & finite)).sum().item())
        norms = torch.linalg.vector_norm(features.float(), dim=-1)
        feature_values = {
            "valid_count": int(feature_valid.sum().item()),
            "mask_invalid_feature_count": invalid_mask_count,
            "valid_norm_mean": float(norms[feature_valid].mean().item()) if feature_valid.any() else 0.0,
            "valid_norm_min": float(norms[feature_valid].min().item()) if feature_valid.any() else 0.0,
            "valid_norm_max": float(norms[feature_valid].max().item()) if feature_valid.any() else 0.0,
        }
        add(
            "visual_features",
            "PASS" if invalid_mask_count == 0 and feature_values["valid_count"] > 0 else "FAIL",
            "Valid f_imgseq rows are finite/nonzero and aligned with the model mask.",
            feature_values,
        )

    expected_flags = {
        "has_joint3d": True,
        "has_mano": False,
        "has_2d": False,
        "has_cam": True,
        "spv_incam_only": True,
    }
    bad_flags = {
        key: mask.get(key)
        for key, expected in expected_flags.items()
        if bool(mask.get(key, not expected)) != expected
    }
    add(
        "show3d_supervision_flags",
        "PASS" if not bad_flags else "FAIL",
        (
            "Joint-only camera supervision is intentional: MANO/j2d/global-motion "
            "losses are disabled by masks."
            if not bad_flags
            else f"Unexpected SHOW3D supervision flags: {bad_flags}"
        ),
        {key: bool(mask.get(key)) for key in expected_flags},
    )

    condition_mask = sample.get("condition_mask", {})
    condition_values = {}
    condition_ok = isinstance(condition_mask, dict)
    expected_condition_values = {
        "has_2d_mask": False,
        "has_cam_mask": False,
        "has_scene_mask": True,
    }
    for key, expected in expected_condition_values.items():
        value = condition_mask.get(key) if isinstance(condition_mask, dict) else None
        if not torch.is_tensor(value) or tuple(value.shape) != (length,) or value.dtype != torch.bool:
            condition_ok = False
            condition_values[key] = None
            continue
        true_count = int(value.sum().item())
        condition_values[key] = {
            "true_count": true_count,
            "length": length,
        }
        if bool(value.any()) != expected or bool(value.all()) != expected:
            condition_ok = False
    add(
        "show3d_condition_masks",
        "PASS" if condition_ok else "FAIL",
        (
            "Scene conditioning is enabled; kp2d and camera-motion conditioning are "
            "disabled for SHOW3D as configured."
            if condition_ok
            else "SHOW3D condition masks differ from the configured scene-only route."
        ),
        condition_values,
    )

    mano_zero = True
    for mano_key in ("mano_params_c", "mano_params_w"):
        for value in sample.get(mano_key, {}).values():
            if torch.is_tensor(value) and bool((value != 0).any()):
                mano_zero = False
    add(
        "dummy_mano_payload",
        "PASS" if bool(mask.get("has_mano", False)) or mano_zero else "WARN",
        (
            "MANO tensors are zero placeholders and are safely ignored because has_mano=false."
            if mano_zero and not bool(mask.get("has_mano", False))
            else "MANO payload/mask relationship is nonstandard; inspect before enabling MANO loss."
        ),
    )

    route_has_text = not bool(source.force_no_text)
    has_text = bool(sample.get("has_text", False))
    text_embed = sample.get("text_embed")
    embed_nonzero = bool(torch.is_tensor(text_embed) and (text_embed != 0).any())
    text_ok = has_text == route_has_text and embed_nonzero == route_has_text
    add(
        "text_route",
        "PASS" if text_ok else "FAIL",
        (
            "Text route carries a nonzero cached embedding."
            if route_has_text and text_ok
            else "Reconstruction route clears caption/has_text/text_embed."
            if not route_has_text and text_ok
            else "Text route flags or embedding do not match force_no_text."
        ),
        {
            "force_no_text": bool(source.force_no_text),
            "has_text": has_text,
            "text_embed_nonzero": embed_nonzero,
            "text_option_index": int(sample.get("text_option_index", -1)),
        },
    )

    coord_state = str(sample.get("text_option_coord_state", ""))
    raw_known = all(state in KNOWN_COORD_STATES for state in raw.raw_coord_states)
    option_index = int(sample.get("text_option_index", -1))
    expected_coord_state = (
        raw.raw_coord_states[option_index]
        if 0 <= option_index < len(raw.raw_coord_states)
        else None
    )
    coord_ok = (
        coord_state in KNOWN_COORD_STATES
        and raw_known
        and (expected_coord_state is None or coord_state == expected_coord_state)
    )
    add(
        "text_coordinate_state",
        "PASS" if coord_ok else "WARN",
        (
            f"Selected coordinate state is {coord_state!r}."
            if coord_ok
            else "Materialized text_option_coord_state is not a canonical value; loader falls back to 'unknown'."
        ),
        {
            "selected": coord_state,
            "expected_from_repaired_materialized_value": expected_coord_state,
            "materialized_values_after_display_decode": raw.raw_coord_states,
        },
    )

    if raw.wrapped_string_fields:
        add(
            "materialized_string_encoding",
            "WARN",
            (
                "Materialized H5 contains stringified bytes (for example b'...'). "
                "The visualization repaired them only for RGB display; the current "
                "loader still sees wrapped text strings and drops image_paths when offline."
            ),
            raw.wrapped_string_fields,
        )
    else:
        add(
            "materialized_string_encoding",
            "PASS",
            "H5 variable-length strings are decoded without a bytes-repr wrapper.",
        )

    caption = str(sample.get("caption", ""))
    caption_wrapped = len(caption) >= 3 and caption.startswith(("b'", 'b"'))
    if caption_wrapped and route_has_text:
        add(
            "selected_caption_encoding",
            "WARN",
            "The actual dataloader caption retains a literal b'...' wrapper; cached text_embed remains usable but caption semantics/logging are dirty.",
            {"caption_preview": caption[:160]},
        )
    else:
        add(
            "selected_caption_encoding",
            "PASS",
            "Selected caption has no literal bytes wrapper, or the reconstruction route intentionally cleared it.",
        )

    world_frame = str(sample.get("world_frame", sample.get("meta", {}).get("world_frame", "")))
    physical = bool(sample.get("world_frame_is_physical", sample.get("meta", {}).get("world_frame_is_physical", True)))
    add(
        "world_frame_semantics",
        "PASS" if world_frame == "show3d_rig_attached" and not physical else "WARN",
        "joints_3d_w is a moving rig-attached frame, not a physical global world/c0; global-motion losses must remain masked.",
        {"world_frame": world_frame, "world_frame_is_physical": physical},
    )

    xyzmap = sample.get("xyzmap")
    if torch.is_tensor(xyzmap):
        finite = torch.isfinite(xyzmap).all(dim=-1)
        positive = finite & (xyzmap[..., 2] > 0)
        xyz_values = {
            "shape": list(xyzmap.shape),
            "finite_ratio": float(finite.float().mean().item()),
            "positive_depth_ratio": float(positive.float().mean().item()),
            "positive_depth_median_m": float(xyzmap[..., 2][positive].median().item()) if positive.any() else 0.0,
        }
        add(
            "scene_xyzmap",
            "PASS" if xyz_values["finite_ratio"] == 1.0 and xyz_values["positive_depth_ratio"] > 0.1 else "WARN",
            "DA3 xyzmap is finite and contains usable positive scene depth.",
            xyz_values,
        )

    depth_info = sample.get("depth_alignment_info", {})
    if isinstance(depth_info, dict) and depth_info:
        mean_mm = float(depth_info.get("mean_error_mm", 0.0))
        median_mm = float(depth_info.get("median_error_mm", 0.0))
        status = "PASS" if median_mm <= 50.0 and mean_mm <= 100.0 else "WARN"
        add(
            "depth_alignment_quality",
            status,
            "DA3 scale alignment error is a data-quality metric, not a loader shape error.",
            {
                "mean_error_mm": mean_mm,
                "median_error_mm": median_mm,
                "num_valid_joints": int(depth_info.get("num_valid_joints", 0)),
            },
        )

    return checks, metrics


def audit_batch(
    batch: dict[str, Any],
    samples: list[dict[str, Any]],
    cfg: Any,
    torch: Any,
) -> list[CheckResult]:
    checks: list[CheckResult] = []
    batch_size = len(samples)
    lengths = [int(sample["length"]) for sample in samples]
    max_length = max(lengths)

    length_tensor = batch.get("length")
    length_ok = (
        torch.is_tensor(length_tensor)
        and tuple(length_tensor.shape) == (batch_size,)
        and length_tensor.tolist() == lengths
    )
    checks.append(
        CheckResult(
            "collate_lengths",
            "PASS" if length_ok else "FAIL",
            "Batch length tensor preserves every selected sample length.",
            {"expected": lengths, "actual": json_safe(length_tensor)},
        )
    )

    shape_errors = []
    for key, trailing in SHOW3D_REQUIRED_SEQUENCE_SHAPES.items():
        value = batch.get(key)
        expected = (batch_size, max_length, *trailing)
        if not torch.is_tensor(value) or tuple(value.shape) != expected:
            shape_errors.append(
                f"{key}={getattr(value, 'shape', type(value).__name__)}, expected={expected}"
            )
    checks.append(
        CheckResult(
            "collated_core_shapes",
            "PASS" if not shape_errors else "FAIL",
            "Batch dimension and temporal padding match the model contract."
            if not shape_errors
            else "; ".join(shape_errors),
        )
    )

    scene_img = batch.get("scene_first_img")
    scene_xyz = batch.get("scene_xyzmap")
    resize_short_side = int(cfg.model.pipeline.scene_encoder.get("resize_short_side", 0) or 0)
    patch_size = int(cfg.model.pipeline.scene_encoder.get("patch_size", 14))
    scene_ok = (
        torch.is_tensor(scene_img)
        and torch.is_tensor(scene_xyz)
        and tuple(scene_img.shape) == tuple(scene_xyz.shape)
        and scene_img.ndim == 4
        and int(scene_img.shape[0]) == batch_size
        and int(scene_img.shape[1]) % patch_size == 0
        and int(scene_img.shape[2]) % patch_size == 0
        and min(int(scene_img.shape[1]), int(scene_img.shape[2])) == resize_short_side
    )
    checks.append(
        CheckResult(
            "scene_collate",
            "PASS" if scene_ok else "FAIL",
            "first_img and xyzmap are jointly resized/padded to scene encoder patch geometry.",
            {
                "scene_first_img_shape": list(scene_img.shape) if torch.is_tensor(scene_img) else None,
                "scene_xyzmap_shape": list(scene_xyz.shape) if torch.is_tensor(scene_xyz) else None,
                "resize_short_side": resize_short_side,
                "patch_size": patch_size,
                "original_first_img_kept": "first_img" in batch,
                "original_xyzmap_kept": "xyzmap" in batch,
            },
        )
    )
    return checks


def uniform_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        return []
    if count < 0 or length <= count:
        return list(range(length))
    if count == 1:
        return [0]
    return sorted(
        {
            int(round(position * (length - 1) / (count - 1)))
            for position in range(count)
        }
    )


class FrameReader:
    def __init__(self, cv2: Any) -> None:
        self.cv2 = cv2
        self.captures: dict[str, Any] = {}
        self.next_frame: dict[str, int] = {}

    def read_bgr(self, uri: str) -> Any:
        if "#frame=" not in uri:
            image = self.cv2.imread(uri)
            if image is None:
                raise FileNotFoundError(uri)
            return image
        video_path, frame_text = uri.rsplit("#frame=", 1)
        frame_index = int(frame_text)
        capture = self.captures.get(video_path)
        if capture is None:
            capture = self.cv2.VideoCapture(video_path)
            if not capture.isOpened():
                raise OSError(f"Failed to open video: {video_path}")
            self.captures[video_path] = capture
            self.next_frame[video_path] = 0
        gap = frame_index - self.next_frame[video_path]
        if 0 < gap <= 64:
            for _ in range(gap):
                if not capture.grab():
                    raise OSError(f"Failed seeking {video_path} to {frame_index}")
        elif gap != 0:
            capture.set(self.cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        self.next_frame[video_path] = frame_index + 1
        if not ok or frame is None:
            raise OSError(f"Failed reading {video_path} frame {frame_index}")
        return frame

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


def draw_box(image: Any, box: Any, color: tuple[int, int, int], label: str, cv2: Any) -> None:
    cx, cy, side = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (cx, cy, side)) or side <= 0:
        return
    p0 = (int(round(cx - side / 2)), int(round(cy - side / 2)))
    p1 = (int(round(cx + side / 2)), int(round(cy + side / 2)))
    cv2.rectangle(image, p0, p1, color, 3, cv2.LINE_AA)
    cv2.putText(
        image,
        label,
        (p0[0], max(22, p0[1] - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_skeleton(
    image: Any,
    points: Any,
    valid: Any,
    color: tuple[int, int, int],
    cv2: Any,
    *,
    radius: int = 4,
) -> None:
    for start, end in HAND_EDGES:
        if bool(valid[start]) and bool(valid[end]):
            p0 = tuple(points[start].round().astype("int32"))
            p1 = tuple(points[end].round().astype("int32"))
            cv2.line(image, p0, p1, color, 3, cv2.LINE_AA)
    for joint_index in valid.nonzero()[0]:
        point = tuple(points[int(joint_index)].round().astype("int32"))
        cv2.circle(image, point, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)


def project_numpy(points: Any, K: Any, np: Any) -> tuple[Any, Any]:
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-6)
    uv = np.zeros((*points.shape[:-1], 2), dtype=np.float32)
    selected = points[valid]
    if selected.size:
        uv[valid, 0] = K[0, 0] * selected[:, 0] / selected[:, 2] + K[0, 2]
        uv[valid, 1] = K[1, 1] * selected[:, 1] / selected[:, 2] + K[1, 2]
    return uv, valid


def annotate_frame(
    frame_bgr: Any,
    sample: dict[str, Any],
    raw: RawDisplayData,
    frame_index: int,
    cv2: Any,
    np: Any,
) -> Any:
    image = frame_bgr.copy()
    conditioning = sample["bbx_xys"].detach().cpu().numpy()
    tight = sample["bbx_tight_xys"].detach().cpu().numpy()
    bbox_valid = sample["mask"]["has_bbx_mask"].detach().cpu().numpy()
    kp2d = sample["kp2d"].detach().cpu().numpy()
    joints_c = sample["joints_3d_c"].detach().cpu().numpy()
    joint_valid = sample["mask"]["joint_valid_mask"].detach().cpu().numpy()
    K = sample["K_fullimg"].detach().cpu().numpy()
    reprojected, depth_valid = project_numpy(joints_c[frame_index], K, np)

    for hand_index, hand_name in enumerate(HAND_NAMES):
        if raw.packaged_bbox_valid[frame_index, hand_index]:
            draw_box(
                image,
                tight[frame_index, hand_index],
                TIGHT_BGR,
                f"tight:{hand_name}",
                cv2,
            )
            draw_box(
                image,
                raw.packaged_bbx_xys[frame_index, hand_index],
                PACKAGED_BGR,
                f"h5 x1.5:{hand_name}",
                cv2,
            )
        if bbox_valid[frame_index, hand_index]:
            draw_box(
                image,
                conditioning[frame_index, hand_index],
                CONDITIONING_BGR,
                f"loader:{hand_name}",
                cv2,
            )
        valid = joint_valid[frame_index, hand_index]
        draw_skeleton(
            image,
            kp2d[frame_index, hand_index],
            valid,
            LEFT_BGR if hand_index == 0 else RIGHT_BGR,
            cv2,
        )
        reproj_valid = valid & depth_valid[hand_index]
        for point in reprojected[hand_index, reproj_valid]:
            cv2.circle(
                image,
                tuple(point.round().astype("int32")),
                2,
                REPROJECTED_BGR,
                -1,
                cv2.LINE_AA,
            )
    title = (
        f"packed={frame_index} visual={sample.get('visual_condition_source', 'primary')} "
        f"valid_joints={int(joint_valid[frame_index].sum())}"
    )
    cv2.putText(
        image,
        title,
        (18, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        5,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        title,
        (18, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return image


def make_montage(
    sample: dict[str, Any],
    raw: RawDisplayData,
    output_path: Path,
    frame_count: int,
    cv2: Any,
    np: Any,
) -> list[int]:
    indices = uniform_indices(int(sample["length"]), frame_count)
    reader = FrameReader(cv2)
    panels = []
    try:
        for frame_index in indices:
            frame = reader.read_bgr(raw.image_paths[frame_index])
            panel = annotate_frame(frame, sample, raw, frame_index, cv2, np)
            target_width = 640
            scale = target_width / panel.shape[1]
            panel = cv2.resize(
                panel,
                (target_width, int(round(panel.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            panels.append(panel)
    finally:
        reader.close()
    if not panels:
        raise RuntimeError("No frames selected for montage")
    columns = min(2, len(panels))
    rows = int(math.ceil(len(panels) / columns))
    height = max(panel.shape[0] for panel in panels)
    width = max(panel.shape[1] for panel in panels)
    canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        canvas[row * height : row * height + panel.shape[0], column * width : column * width + panel.shape[1]] = panel
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Failed writing montage: {output_path}")
    return indices


def _rr_log_or_clear(rr: Any, path: str, archetype: Any | None, *, static: bool = False) -> None:
    if archetype is None:
        rr.log(path, rr.Clear(recursive=True))
    else:
        rr.log(path, archetype, static=static)


def rr_log_boxes(
    rr: Any,
    path: str,
    boxes: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    label: str,
    np: Any,
) -> None:
    selected = [index for index in range(2) if bool(valid[index]) and float(boxes[index, 2]) > 0]
    if not selected:
        _rr_log_or_clear(rr, path, None)
        return
    centers = np.asarray([boxes[index, :2] for index in selected], dtype=np.float32)
    sizes = np.asarray([[boxes[index, 2], boxes[index, 2]] for index in selected], dtype=np.float32)
    colors = np.tile(np.asarray(color, dtype=np.uint8), (len(selected), 1))
    labels = [f"{label}:{HAND_NAMES[index]}" for index in selected]
    _rr_log_or_clear(
        rr,
        path,
        rr.Boxes2D(centers=centers, sizes=sizes, colors=colors, labels=labels, show_labels=False),
    )


def rr_log_skeleton_2d(
    rr: Any,
    path: str,
    points: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    np: Any,
) -> None:
    rr.log(path, rr.Clear(recursive=True))
    valid_ids = np.flatnonzero(valid)
    if valid_ids.size:
        rr.log(
            f"{path}/points",
            rr.Points2D(
                points[valid_ids],
                colors=np.tile(np.asarray(color, dtype=np.uint8), (len(valid_ids), 1)),
                radii=3.0,
            ),
        )
    strips = [points[[start, end]] for start, end in HAND_EDGES if valid[start] and valid[end]]
    if strips:
        rr.log(
            f"{path}/bones",
            rr.LineStrips2D(strips, colors=np.asarray(color, dtype=np.uint8), radii=1.5),
        )


def rr_log_skeleton_3d(
    rr: Any,
    path: str,
    points: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    np: Any,
    *,
    points_only: bool = False,
) -> None:
    rr.log(path, rr.Clear(recursive=True))
    valid_ids = np.flatnonzero(valid)
    if valid_ids.size:
        rr.log(
            f"{path}/points",
            rr.Points3D(
                points[valid_ids],
                colors=np.tile(np.asarray(color, dtype=np.uint8), (len(valid_ids), 1)),
                radii=0.004 if not points_only else 0.0025,
            ),
        )
    if not points_only:
        strips = [points[[start, end]] for start, end in HAND_EDGES if valid[start] and valid[end]]
        if strips:
            rr.log(
                f"{path}/bones",
                rr.LineStrips3D(strips, colors=np.asarray(color, dtype=np.uint8), radii=0.002),
            )


def start_rerun(rr: Any, output_path: Path, spawn: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("show3d_dataloader_audit", recording_id=output_path.stem)
    if spawn and all(hasattr(rr, name) for name in ("spawn", "set_sinks", "FileSink", "GrpcSink")):
        rr.spawn()
        rr.set_sinks(rr.FileSink(str(output_path)), rr.GrpcSink())
    else:
        rr.save(str(output_path))


def send_blueprint(rr: Any) -> None:
    try:
        import rerun.blueprint as rrb

        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Vertical(
                        rrb.Spatial2DView(origin="/image", name="RGB + loaded fields"),
                        rrb.TextDocumentView(origin="/frame_status", name="frame masks"),
                    ),
                    rrb.Vertical(
                        rrb.Spatial3DView(origin="/camera_space", name="camera-space joints"),
                        rrb.Spatial3DView(origin="/rig_space_nonphysical", name="moving rig frame"),
                        rrb.TimeSeriesView(origin="/metrics", name="numeric errors"),
                        rrb.TextDocumentView(origin="/summary", name="audit summary"),
                    ),
                    column_shares=[1.3, 1.0],
                ),
                collapse_panels=True,
            )
        )
    except Exception as exc:
        print(f"[warn] Rerun blueprint unavailable: {exc}", file=sys.stderr)


def checks_markdown(title: str, checks: Iterable[CheckResult]) -> str:
    lines = [f"# {title}", "", "| status | check | detail |", "|---|---|---|"]
    for check in checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.status} | `{check.name}` | {detail} |")
    lines.extend(
        [
            "",
            "## Overlay legend",
            "",
            "- green box: `bbx_tight_xys` from packaged SHOW3D joints",
            "- blue box: packaged H5 `bbx_xys` (tight ×1.5)",
            "- magenta box: actual dataloader `bbx_xys` after YOLO/GT-aug sidecar selection",
            "- cyan/orange skeleton: stored left/right `kp2d`",
            "- white points: reprojection of loaded `joints_3d_c` through `K_fullimg`",
            "",
            "> `joints_3d_w` is in SHOW3D's moving rig-attached frame. It is intentionally not a physical global world/c0.",
        ]
    )
    return "\n".join(lines)


def write_rerun_recording(
    sample: dict[str, Any],
    raw: RawDisplayData,
    checks: list[CheckResult],
    output_path: Path,
    args: argparse.Namespace,
    cv2: Any,
    np: Any,
    rr: Any,
) -> list[int]:
    indices = uniform_indices(int(sample["length"]), args.max_frames)
    start_rerun(rr, output_path, args.spawn)
    send_blueprint(rr)
    summary_md = checks_markdown("SHOW3D dataloader audit", checks)
    rr.log("/summary", rr.TextDocument(summary_md, media_type="text/markdown"), static=True)
    try:
        rr.log("/camera_space", rr.ViewCoordinates.RDF, static=True)
    except Exception:
        pass

    first_img = sample.get("first_img")
    xyzmap = sample.get("xyzmap")
    if first_img is not None and xyzmap is not None:
        image_rgb = first_img.detach().cpu().numpy()
        xyz = xyzmap.detach().cpu().numpy()
        resized = cv2.resize(image_rgb, (xyz.shape[1], xyz.shape[0]), interpolation=cv2.INTER_AREA)
        stride = 4
        xyz_small = xyz[::stride, ::stride]
        rgb_small = resized[::stride, ::stride]
        valid = np.isfinite(xyz_small).all(axis=-1) & (xyz_small[..., 2] > 0)
        rr.log(
            "/camera_space/first_frame_scene_xyzmap",
            rr.Points3D(
                xyz_small[valid],
                colors=rgb_small[valid],
                radii=0.002,
            ),
            static=True,
        )

    conditioning = sample["bbx_xys"].detach().cpu().numpy()
    tight = sample["bbx_tight_xys"].detach().cpu().numpy()
    kp2d = sample["kp2d"].detach().cpu().numpy()
    joints_c = sample["joints_3d_c"].detach().cpu().numpy()
    joints_w = sample["joints_3d_w"].detach().cpu().numpy()
    T_raw = sample["T_w2c_raw"].detach().cpu().numpy()
    K = sample["K_fullimg"].detach().cpu().numpy()
    hand_valid = sample["mask"]["hand_valid_mask"].detach().cpu().numpy()
    joint_valid = sample["mask"]["joint_valid_mask"].detach().cpu().numpy()
    bbox_valid = sample["mask"]["has_bbx_mask"].detach().cpu().numpy()
    feature_valid = sample["mask"]["has_f_imgseq_mask"].detach().cpu().numpy()
    projected, depth_valid = project_numpy(joints_c, K, np)
    from_world = np.einsum("fij,fhkj->fhki", T_raw[:, :3, :3], joints_w) + T_raw[:, None, None, :3, 3]

    reader = FrameReader(cv2)
    try:
        for frame_index in indices:
            rr.set_time("packed_frame", sequence=frame_index)
            frame_bgr = reader.read_bgr(raw.image_paths[frame_index])
            ok, encoded = cv2.imencode(
                ".jpg",
                frame_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
            )
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for frame {frame_index}")
            rr.log(
                "/image/rgb",
                rr.EncodedImage(contents=encoded.tobytes(), media_type="image/jpeg"),
            )
            rr_log_boxes(
                rr,
                "/image/bbox/tight",
                tight[frame_index],
                raw.packaged_bbox_valid[frame_index],
                TIGHT_RGBA,
                "tight",
                np,
            )
            rr_log_boxes(
                rr,
                "/image/bbox/packaged_x1p5",
                raw.packaged_bbx_xys[frame_index],
                raw.packaged_bbox_valid[frame_index],
                PACKAGED_RGBA,
                "packaged x1.5",
                np,
            )
            rr_log_boxes(
                rr,
                "/image/bbox/actual_conditioning",
                conditioning[frame_index],
                bbox_valid[frame_index],
                CONDITIONING_RGBA,
                str(sample.get("visual_condition_source", "primary")),
                np,
            )
            for hand_index, hand_name in enumerate(HAND_NAMES):
                valid = joint_valid[frame_index, hand_index]
                color = LEFT_RGBA if hand_index == 0 else RIGHT_RGBA
                rr_log_skeleton_2d(
                    rr,
                    f"/image/kp2d/{hand_name}",
                    kp2d[frame_index, hand_index],
                    valid,
                    color,
                    np,
                )
                reproj_valid = valid & depth_valid[frame_index, hand_index]
                reproj_points = projected[frame_index, hand_index, reproj_valid]
                _rr_log_or_clear(
                    rr,
                    f"/image/reprojected/{hand_name}",
                    rr.Points2D(reproj_points, colors=[REPROJECTED_RGBA], radii=1.5)
                    if len(reproj_points)
                    else None,
                )
                rr_log_skeleton_3d(
                    rr,
                    f"/camera_space/{hand_name}/joints_c",
                    joints_c[frame_index, hand_index],
                    valid,
                    color,
                    np,
                )
                rr_log_skeleton_3d(
                    rr,
                    f"/camera_space/{hand_name}/T_raw_joints_w",
                    from_world[frame_index, hand_index],
                    valid,
                    FROM_WORLD_RGBA,
                    np,
                    points_only=True,
                )
                rr_log_skeleton_3d(
                    rr,
                    f"/rig_space_nonphysical/{hand_name}/joints_w",
                    joints_w[frame_index, hand_index],
                    valid,
                    color,
                    np,
                )

            reprojection_l2 = np.linalg.norm(projected[frame_index] - kp2d[frame_index], axis=-1)
            valid_reproj = joint_valid[frame_index] & depth_valid[frame_index]
            w2c_l2 = np.linalg.norm(from_world[frame_index] - joints_c[frame_index], axis=-1)
            rr.log(
                "/metrics/reprojection_max_px",
                rr.Scalars(float(reprojection_l2[valid_reproj].max()) if valid_reproj.any() else 0.0),
            )
            rr.log(
                "/metrics/world_to_camera_max_m",
                rr.Scalars(float(w2c_l2[joint_valid[frame_index]].max()) if joint_valid[frame_index].any() else 0.0),
            )
            rr.log(
                "/frame_status",
                rr.TextDocument(
                    (
                        f"packed frame: `{frame_index}`  \n"
                        f"hand_valid: `{hand_valid[frame_index].tolist()}`  \n"
                        f"bbox_valid: `{bbox_valid[frame_index].tolist()}`  \n"
                        f"f_imgseq_valid: `{feature_valid[frame_index].tolist()}`  \n"
                        f"valid joints (L/R): `{joint_valid[frame_index].sum(axis=-1).tolist()}`"
                    ),
                    media_type="text/markdown",
                ),
            )
    finally:
        reader.close()
        for name in ("disconnect", "shutdown"):
            function = getattr(rr, name, None)
            if function is not None:
                try:
                    function()
                    break
                except Exception:
                    pass
    return indices


def _field_detail(row: dict[str, Any]) -> str:
    if row.get("kind") == "tensor":
        if "true_ratio" in row:
            return f"true={row['true_count']}/{row['numel']} ({row['true_ratio']:.3f})"
        if row.get("empty"):
            return "empty"
        finite = (
            f"finite={row['finite_ratio']:.3f}; "
            if "finite_ratio" in row
            else ""
        )
        return f"{finite}min={row.get('min', 0):.4g}; max={row.get('max', 0):.4g}; mean={row.get('mean', 0):.4g}"
    if row.get("kind") in {"list", "tuple"}:
        return f"len={row.get('length')}; preview={str(row.get('preview'))[:120]}"
    if row.get("kind") == "mapping":
        return f"keys={row.get('size')}"
    return str(row.get("value", ""))[:160]


def fields_markdown(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [f"## {title}", "", "| field | type | shape | summary |", "|---|---|---|---|"]
    for row in rows:
        field = str(row.get("field", "")).replace("|", "\\|")
        kind = str(row.get("kind", ""))
        dtype = row.get("dtype")
        type_text = f"{kind}/{dtype}" if dtype else kind
        shape = str(row.get("shape", ""))
        detail = _field_detail(row).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{field}` | {type_text} | `{shape}` | {detail} |")
    return "\n".join(lines)


def route_slug(source_name: str, visual_source: str) -> str:
    value = f"{source_name}__{visual_source}"
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", value).strip("_")


def summarize_status(checks: Iterable[CheckResult]) -> dict[str, int]:
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for check in checks:
        counts[check.status] = counts.get(check.status, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cv2, h5py, np, torch = import_runtime()
    rr = None if args.no_rerun else import_rerun()
    cfg = build_experiment_cfg(args.exp)
    sources = choose_show3d_sources(cfg, args.source_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root_report: dict[str, Any] = {
        "experiment": args.exp,
        "visual_source_request": args.visual_source,
        "seed": args.seed,
        "sample_indices": args.sample_index,
        "routes": [],
    }
    markdown_sections = [
        "# SHOW3D current-dataloader audit",
        "",
        f"Experiment: `{args.exp}`",
        "",
        "This report was produced through the configured `HandDataset` and training `collate_by_length` path.",
    ]
    any_fail = False
    dataset_index_cache: dict[str, Any] = {}

    for source in sources:
        source_name = str(source.name)
        print(
            f"[build] source={source_name} visual={args.visual_source} dir={source.data_dir}",
            flush=True,
        )
        cache_key = dataset_index_cache_key(source, args.visual_source)
        if cache_key is not None and cache_key in dataset_index_cache:
            dataset = clone_dataset_for_route(
                dataset_index_cache[cache_key],
                cfg,
                source,
            )
            print(
                f"[build] reused read-only sidecar index for source={source_name}",
                flush=True,
            )
        else:
            dataset = build_source_dataset(cfg, source, args.visual_source)
            if cache_key is not None:
                dataset_index_cache[cache_key] = dataset
        samples, batch = load_actual_batch(
            cfg,
            dataset,
            args.sample_index,
            seed=args.seed,
        )
        selected_visual_sources = sorted(
            {str(sample.get("visual_condition_source", "primary")) for sample in samples}
        )
        visual_label = args.visual_source
        if args.visual_source == "configured":
            visual_label = "+".join(selected_visual_sources)
        route_name = route_slug(source_name, visual_label)
        route_dir = args.output_dir / route_name
        route_dir.mkdir(parents=True, exist_ok=True)

        batch_rows = flatten_field_summaries(batch, torch)
        batch_checks = audit_batch(batch, samples, cfg, torch)
        (route_dir / "batch_fields.json").write_text(
            json.dumps(batch_rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        route_entry: dict[str, Any] = {
            "source_name": source_name,
            "data_dir": str(source.data_dir),
            "force_no_text": bool(source.force_no_text),
            "visual_sources": selected_visual_sources,
            "batch_fields": str(route_dir / "batch_fields.json"),
            "batch_checks": [asdict(check) for check in batch_checks],
            "samples": [],
        }
        markdown_sections.extend(
            [
                "",
                f"# Route: `{source_name}` / `{visual_label}`",
                "",
                checks_markdown("Post-collate checks", batch_checks),
                "",
                fields_markdown("Post-collate fields", batch_rows),
            ]
        )

        for local_index, (dataset_index, sample) in enumerate(zip(args.sample_index, samples)):
            source_file = Path(str(sample["source_file"]))
            raw = load_raw_display_data(source_file, h5py, np)
            checks, geometry_metrics = audit_sample(sample, raw, source, torch)
            all_checks = [*checks, *batch_checks]
            counts = summarize_status(all_checks)
            any_fail = any_fail or counts.get("FAIL", 0) > 0
            sample_dir = route_dir / f"idx_{dataset_index:06d}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            pre_rows = flatten_field_summaries(sample, torch)
            (sample_dir / "pre_collate_fields.json").write_text(
                json.dumps(pre_rows, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            montage_path = sample_dir / "overlay.png"
            montage_indices = make_montage(
                sample,
                raw,
                montage_path,
                args.montage_frames,
                cv2,
                np,
            )
            rerun_path = sample_dir / "dataloader.rrd"
            rerun_indices: list[int] = []
            if rr is not None:
                rerun_indices = write_rerun_recording(
                    sample,
                    raw,
                    checks,
                    rerun_path,
                    args,
                    cv2,
                    np,
                    rr,
                )

            sample_report = {
                "dataset_index": dataset_index,
                "source_file": str(source_file),
                "join_key": str(sample.get("join_key", "")),
                "visual_condition_source": str(sample.get("visual_condition_source", "primary")),
                "external_imgseq_path": str(sample.get("external_imgseq_path", "")),
                "status_counts": counts,
                "checks": [asdict(check) for check in checks],
                "geometry_metrics": geometry_metrics,
                "wrapped_string_fields": raw.wrapped_string_fields,
                "montage": str(montage_path),
                "montage_frames": montage_indices,
                "rerun": str(rerun_path) if rr is not None else None,
                "rerun_frames": rerun_indices,
                "pre_collate_fields": str(sample_dir / "pre_collate_fields.json"),
            }
            (sample_dir / "summary.json").write_text(
                json.dumps(sample_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            route_entry["samples"].append(sample_report)
            markdown_sections.extend(
                [
                    "",
                    f"## Sample index `{dataset_index}`",
                    "",
                    f"- source: `{source_file}`",
                    f"- actual visual source: `{sample_report['visual_condition_source']}`",
                    f"- status: `{counts}`",
                    f"- montage: `{montage_path}`",
                    f"- Rerun: `{rerun_path if rr is not None else 'disabled'}`",
                    "",
                    checks_markdown("Pre-collate checks", checks),
                    "",
                    fields_markdown("Pre-collate fields", pre_rows),
                ]
            )
            print(
                f"[audit] source={source_name} idx={dataset_index} "
                f"visual={sample_report['visual_condition_source']} status={counts}",
                flush=True,
            )

        route_entry["status_counts"] = summarize_status(
            [
                CheckResult(**check)
                for check in route_entry["batch_checks"]
            ]
            + [
                CheckResult(**check)
                for sample_report in route_entry["samples"]
                for check in sample_report["checks"]
            ]
        )
        root_report["routes"].append(route_entry)

    root_report["status_counts"] = {
        status: sum(route["status_counts"].get(status, 0) for route in root_report["routes"])
        for status in ("PASS", "WARN", "FAIL")
    }
    summary_path = args.output_dir / "summary.json"
    report_path = args.output_dir / "report.md"
    summary_path.write_text(
        json.dumps(root_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report_path.write_text("\n".join(markdown_sections) + "\n", encoding="utf-8")
    print(f"[done] summary={summary_path.resolve()}", flush=True)
    print(f"[done] report={report_path.resolve()}", flush=True)
    if args.strict and any_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
