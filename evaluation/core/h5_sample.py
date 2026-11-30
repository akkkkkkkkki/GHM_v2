from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from dataset.ego_image_paths import (
    DEFAULT_DIRECT_RGB_ROOT,
    resolve_sample_image_paths,
)
from script.eval_metrics.rgb_overlay import apply_rgb_overlay


TENSOR_KEYS = (
    "K_fullimg",
    "R_c2gv",
    "T_w2c",
    "T_w2c_raw",
    "bbx_xys",
    "cam_angvel",
    "cam_tvel",
    "gravity_vec",
    "joint_confidence",
    "joints_3d_c",
    "joints_3d_w",
    "kp2d",
)
GROUP_KEYS = ("mano_params_c", "mano_params_w", "mask")
META_KEYS = ("img_paths", "raw_dataset_idxs", "raw_frame_ids")
ATTR_KEYS = (
    "caption",
    "dataset_schema_version",
    "has_text",
    "hot3d_left_beta_refit_beta_field",
    "hot3d_left_beta_refit_complete",
    "hot3d_left_beta_refit_mapping_sha256",
    "hot3d_left_beta_refit_schema",
    "hot3d_left_beta_refit_shape_key",
    "hot3d_left_gt_convention",
    "hot3d_v7_schema",
    "join_key",
    "length",
    "text_embed_source",
)
EGODEX_BBOX_POLICY_VERSION = "egodex_projected_joints_bbox_sanity_v2"
EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO = 2.0


def egodex_bbox_source(
    scale_factor: float = 1.5,
    max_size_to_image_ratio: float = EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO,
) -> str:
    return (
        f"joints_3d_c_projection_square_x{scale_factor:g}_"
        f"max{max_size_to_image_ratio:g}x_image_intersection_v2"
    )


def decode_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype.kind in {"O", "S", "U"}:
        if value.ndim == 0:
            return decode_value(value.item())
        return [decode_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_dataset(dataset) -> Any:
    if dataset.dtype.kind in {"O", "S", "U"}:
        try:
            return decode_value(dataset.asstr()[()])
        except (AttributeError, TypeError):
            return decode_value(dataset[()])
    return dataset[()]


def read_group(group) -> dict[str, Any]:
    values = {key: read_dataset(group[key]) for key in group.keys()}
    values.update({key: decode_value(value) for key, value in group.attrs.items()})
    return values


def load_h5_sample(path: Path) -> dict[str, Any]:
    import h5py

    sample: dict[str, Any] = {"sample_path": str(path)}
    with h5py.File(path, "r") as h5_file:
        for key in TENSOR_KEYS:
            if key in h5_file:
                sample[key] = read_dataset(h5_file[key])
        for key in GROUP_KEYS:
            if key in h5_file:
                sample[key] = read_group(h5_file[key])

        meta: dict[str, Any] = {}
        if "meta" in h5_file:
            meta.update(
                {
                    key: decode_value(value)
                    for key, value in h5_file["meta"].attrs.items()
                }
            )
            for key in META_KEYS:
                if key in h5_file["meta"]:
                    meta[key] = read_dataset(h5_file["meta"][key])
        if "img_paths" not in meta and "image_paths" in h5_file:
            raw_paths = read_dataset(h5_file["image_paths"])
            meta["img_paths"] = [
                str(decode_value(value))
                for value in np.asarray(raw_paths).reshape(-1).tolist()
            ]
        if "img_paths" not in meta and "image_paths" in h5_file.attrs:
            raw_paths = decode_value(h5_file.attrs["image_paths"])
            if isinstance(raw_paths, str):
                raw_paths = json.loads(raw_paths)
            if not isinstance(raw_paths, (list, tuple)):
                raise TypeError(
                    f"Expected image_paths to decode to a list in {path}, "
                    f"got {type(raw_paths).__name__}"
                )
            meta["img_paths"] = [str(decode_value(value)) for value in raw_paths]
        for key in ATTR_KEYS:
            if key in h5_file.attrs:
                sample[key] = decode_value(h5_file.attrs[key])
        if "length" not in sample and "bbx_xys" in sample:
            sample["length"] = int(sample["bbx_xys"].shape[0])
        if "join_key" not in sample:
            sample["join_key"] = path.stem
        sample["meta"] = meta
    return sample


def egodex_video_path(sample: dict[str, Any], image_root: Path) -> Path:
    meta = sample.get("meta")
    if not isinstance(meta, dict):
        raise KeyError("EgoDex sample has no meta group")
    sequence_id = meta.get("sequence_id")
    if not sequence_id:
        raise KeyError("EgoDex sample meta has no sequence_id")
    relative = Path(str(sequence_id))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe EgoDex sequence_id: {sequence_id!r}")
    return image_root / relative.with_suffix(".mp4")


def prepare_egodex_frame_paths(
    sample: dict[str, Any],
    image_root: Path,
    frame_cache_dir: Path,
    length: int | None = None,
) -> list[str]:
    """Extract the packaged EgoDex clip's frames once and attach img_paths.

    The v5 H5 stores a source ``sequence_id`` rather than materialized image
    paths. Frames are kept next to the corresponding eval sequence so HaWoR
    and WiLoR can share the same persistent cache.
    """
    meta = sample.get("meta")
    if not isinstance(meta, dict):
        raise KeyError("EgoDex sample has no meta group")
    video_path = egodex_video_path(sample, image_root)
    if not video_path.is_file():
        raise FileNotFoundError(f"EgoDex source video not found: {video_path}")

    frame_count = int(length if length is not None else sample.get("length", 0))
    if frame_count <= 0:
        raise ValueError(f"Invalid EgoDex sample length: {frame_count}")
    first_frame = int(meta.get("first_frame_offset", 0))
    if first_frame < 0:
        raise ValueError(f"Invalid EgoDex first_frame_offset: {first_frame}")

    frame_cache_dir.mkdir(parents=True, exist_ok=True)
    paths = [frame_cache_dir / f"frame_{index:06d}.jpg" for index in range(frame_count)]
    if all(path.is_file() for path in paths):
        meta["img_paths"] = [str(path) for path in paths]
        meta["source_video_path"] = str(video_path)
        return meta["img_paths"]

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open EgoDex source video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        for index, path in enumerate(paths):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"EgoDex video ended before packaged frame {index} "
                    f"(source frame {first_frame + index}): {video_path}"
                )
            if path.is_file():
                continue
            temporary_path = path.with_suffix(".tmp.jpg")
            if not cv2.imwrite(str(temporary_path), frame):
                raise RuntimeError(
                    f"Could not write extracted EgoDex frame: {temporary_path}"
                )
            temporary_path.replace(path)
    finally:
        capture.release()

    meta["img_paths"] = [str(path) for path in paths]
    meta["source_video_path"] = str(video_path)
    return meta["img_paths"]


def prepare_image_paths(
    sample: dict[str, Any],
    image_root: Path,
    frame_cache_dir: Path | None,
    length: int | None = None,
    direct_rgb_root: Path | None = DEFAULT_DIRECT_RGB_ROOT,
) -> None:
    _prepare_base_image_paths(
        sample, image_root, frame_cache_dir, length, direct_rgb_root
    )
    apply_rgb_overlay(sample)


def _prepare_base_image_paths(
    sample: dict[str, Any],
    image_root: Path,
    frame_cache_dir: Path | None,
    length: int | None,
    direct_rgb_root: Path | None,
) -> None:
    meta = sample.get("meta")
    dataset_id = (
        str(meta.get("dataset_id", "")).lower() if isinstance(meta, dict) else ""
    )
    if dataset_id == "egodex":
        if frame_cache_dir is None:
            raise ValueError("EgoDex image evaluation requires frame_cache_dir")
        prepare_egodex_frame_paths(sample, image_root, frame_cache_dir, length=length)
        return

    # Packaged samples may retain absolute paths from the machine that created
    # them. Prefer the relocatable mano-hand RGB cache inferred from the
    # package's <dataset>/<split>/seq_N.h5 location. Keep embedded paths as a
    # compatibility fallback for synthetic packages and datasets not covered
    # by the shared cache.
    sample_path_value = sample.get("sample_path")
    if not isinstance(meta, dict) or not sample_path_value or direct_rgb_root is None:
        return
    sample_path = Path(str(sample_path_value))
    try:
        paths, dataset_dir, source_path = resolve_sample_image_paths(
            sample_path=sample_path,
            sample=sample,
            data_dir=sample_path.parent,
            ego_img_root=None,
            direct_rgb_root=direct_rgb_root,
        )
    except (FileNotFoundError, KeyError):
        return

    expected_length = int(sample.get("length", len(paths)))
    if len(paths) != expected_length:
        raise ValueError(
            f"Image-path length mismatch for {sample_path}: "
            f"resolved={len(paths)}, expected={expected_length}"
        )
    meta["img_paths"] = paths
    meta["img_paths_dataset"] = dataset_dir
    meta["img_paths_source"] = str(source_path)


def load_eval_sample(path: Path) -> dict[str, Any]:
    if path.suffix == ".h5":
        sample = load_h5_sample(path)
        prepare_egodex_bboxes(sample)
        return sample

    from script.eval_metrics.model_metrics import load_pt

    sample = load_pt(path)
    prepare_egodex_bboxes(sample)
    return sample


def prepare_egodex_bboxes(
    sample: dict[str, Any],
    scale_factor: float = 1.5,
    max_size_to_image_ratio: float = EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO,
) -> bool:
    """Fill EgoDex's placeholder boxes with its packaging-time projection rule.

    ``dataset/egodex_clip.py::export_hamer_input`` creates HaMeR crops by
    projecting ``joints_3d_c`` through ``K_fullimg`` and expanding the square
    joint extent by 1.5. The v5 package retains those image features but leaves
    ``bbx_xys`` as zeros, so evaluation reconstructs the same crop metadata.
    Projected boxes larger than twice the inferred image extent, or entirely
    outside the image, are treated as invalid GT and removed from evaluation.
    """
    meta = sample.get("meta")
    dataset_id = (
        str(meta.get("dataset_id", "")).lower() if isinstance(meta, dict) else ""
    )
    if dataset_id != "egodex":
        return False
    if not np.isfinite(max_size_to_image_ratio) or max_size_to_image_ratio <= 0:
        raise ValueError(
            "EgoDex max bbox-to-image ratio must be finite and positive, got "
            f"{max_size_to_image_ratio}"
        )
    if "joints_3d_c" not in sample or "K_fullimg" not in sample:
        raise KeyError("EgoDex bbox projection requires joints_3d_c and K_fullimg")

    joints = np.asarray(sample["joints_3d_c"], dtype=np.float32)
    if joints.ndim == 5 and joints.shape[0] == 1:
        joints = joints[0]
    if joints.ndim != 4 or joints.shape[1:] != (2, 21, 3):
        raise ValueError(
            f"Expected EgoDex joints_3d_c shape (F,2,21,3), got {joints.shape}"
        )
    length = joints.shape[0]

    current = np.asarray(
        sample.get("bbx_xys", np.zeros((length, 2, 3))), dtype=np.float32
    )
    if current.ndim == 4 and current.shape[0] == 1:
        current = current[0]
    if current.shape != (length, 2, 3):
        raise ValueError(
            f"Expected EgoDex bbx_xys shape {(length, 2, 3)}, got {current.shape}"
        )
    # Rebuild even when loading an older materialized sample.pt: previous
    # policy versions may already contain positive but pathological boxes.

    intrinsics = np.asarray(sample["K_fullimg"], dtype=np.float32)
    if intrinsics.ndim == 2:
        intrinsics = np.broadcast_to(intrinsics, (length, 3, 3))
    elif intrinsics.ndim == 4 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics[0]
    if intrinsics.shape != (length, 3, 3):
        raise ValueError(
            f"Expected EgoDex K_fullimg shape (3,3) or (F,3,3), got {intrinsics.shape}"
        )

    mask = sample.setdefault("mask", {})
    joint_valid_value = mask.get("joint_valid_mask") if isinstance(mask, dict) else None
    if joint_valid_value is None:
        joint_valid = np.ones((length, 2, 21), dtype=bool)
    else:
        joint_valid = np.asarray(joint_valid_value, dtype=bool)
        if joint_valid.ndim == 4 and joint_valid.shape[0] == 1:
            joint_valid = joint_valid[0]
        if joint_valid.shape != (length, 2, 21):
            raise ValueError(
                f"Expected EgoDex joint_valid_mask shape {(length, 2, 21)}, got {joint_valid.shape}"
            )

    boxes = np.zeros((length, 2, 3), dtype=np.float32)
    bbox_valid = np.zeros((length, 2), dtype=bool)
    for frame_idx in range(length):
        image_width = float(2.0 * intrinsics[frame_idx, 0, 2])
        image_height = float(2.0 * intrinsics[frame_idx, 1, 2])
        if (
            not np.isfinite(image_width)
            or not np.isfinite(image_height)
            or image_width <= 1.0
            or image_height <= 1.0
        ):
            raise ValueError(
                "Cannot infer a valid EgoDex image extent from K_fullimg principal point: "
                f"frame={frame_idx}, width={image_width}, height={image_height}"
            )
        max_bbox_size = max_size_to_image_ratio * max(image_width, image_height)
        projected_h = (intrinsics[frame_idx] @ joints[frame_idx].reshape(-1, 3).T).T
        projected = (projected_h[:, :2] / (projected_h[:, 2:3] + 1e-6)).reshape(
            2, 21, 2
        )
        positive_depth = joints[frame_idx, :, :, 2] > 0
        for hand_idx in range(2):
            valid = (
                joint_valid[frame_idx, hand_idx]
                & positive_depth[hand_idx]
                & np.isfinite(projected[hand_idx]).all(axis=-1)
            )
            if not np.any(valid):
                continue
            points = projected[hand_idx, valid]
            minimum = points.min(axis=0)
            maximum = points.max(axis=0)
            size = float(np.max(maximum - minimum) * scale_factor)
            center = (minimum + maximum) * 0.5
            half_size = 0.5 * size
            intersects_image = (
                center[0] + half_size >= 0.0
                and center[0] - half_size <= image_width
                and center[1] + half_size >= 0.0
                and center[1] - half_size <= image_height
            )
            if (
                not np.isfinite(size)
                or size <= 1.0
                or size > max_bbox_size
                or not np.isfinite(center).all()
                or not intersects_image
            ):
                continue
            boxes[frame_idx, hand_idx, :2] = center
            boxes[frame_idx, hand_idx, 2] = size
            bbox_valid[frame_idx, hand_idx] = True

    hand_valid_value = mask.get("hand_valid_mask") if isinstance(mask, dict) else None
    if hand_valid_value is None:
        original_hand_valid = np.ones((length, 2), dtype=bool)
    else:
        original_hand_valid = np.asarray(hand_valid_value, dtype=bool)
        if original_hand_valid.ndim == 3 and original_hand_valid.shape[0] == 1:
            original_hand_valid = original_hand_valid[0]
        if original_hand_valid.shape != (length, 2):
            raise ValueError(
                f"Expected EgoDex hand_valid_mask shape {(length, 2)}, "
                f"got {original_hand_valid.shape}"
            )
    filtered_hand_valid = original_hand_valid & bbox_valid

    try:
        import torch

        was_tensor = isinstance(sample.get("bbx_xys"), torch.Tensor)
        sample["bbx_xys"] = torch.from_numpy(boxes) if was_tensor else boxes
        if isinstance(mask.get("joint_valid_mask"), torch.Tensor):
            mask["has_bbx_mask"] = torch.from_numpy(bbox_valid)
        else:
            mask["has_bbx_mask"] = bbox_valid
        if isinstance(hand_valid_value, torch.Tensor):
            mask["hand_valid_mask"] = torch.from_numpy(filtered_hand_valid)
        else:
            mask["hand_valid_mask"] = filtered_hand_valid
    except ImportError:
        sample["bbx_xys"] = boxes
        mask["has_bbx_mask"] = bbox_valid
        mask["hand_valid_mask"] = filtered_hand_valid
    meta["bbox_source"] = egodex_bbox_source(scale_factor, max_size_to_image_ratio)
    meta["bbox_policy_version"] = EGODEX_BBOX_POLICY_VERSION
    meta["bbox_rejected_hand_frames"] = int((original_hand_valid & ~bbox_valid).sum())
    return True


def prepare_egodex_t_w2c_raw(
    sample: dict[str, Any],
    raw_root: Path,
) -> bool:
    """Restore EgoDex raw world-to-camera transforms from its source HDF5.

    The v5 package stores only the first-frame-normalized ``T_w2c``. Models
    using cam0-relative encodings still require the original trajectory. Raw
    EgoDex stores ``transforms/camera`` as camera-to-world, matching the v5
    packer's default, so this helper slices the packaged clip and inverts it.
    """
    meta = sample.get("meta")
    dataset_id = (
        str(meta.get("dataset_id", "")).lower() if isinstance(meta, dict) else ""
    )
    if dataset_id != "egodex":
        return False
    if sample.get("T_w2c_raw") is not None:
        return False
    if not isinstance(meta, dict) or not meta.get("sequence_id"):
        raise KeyError("EgoDex raw camera restoration requires meta.sequence_id")

    relative = Path(str(meta["sequence_id"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe EgoDex sequence_id: {meta['sequence_id']!r}")
    source_h5 = raw_root / relative
    if not source_h5.is_file():
        raise FileNotFoundError(f"EgoDex raw HDF5 not found: {source_h5}")

    import h5py

    with h5py.File(source_h5, "r") as handle:
        key = "transforms/camera"
        if key not in handle:
            raise KeyError(f"{source_h5} has no {key}")
        camera_to_world = np.asarray(handle[key][...], dtype=np.float32)
    if camera_to_world.ndim != 3 or camera_to_world.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected EgoDex transforms/camera shape (F,4,4), got {camera_to_world.shape}"
        )

    first_frame = int(meta.get("first_frame_offset", 0))
    length = int(sample.get("length", 0))
    if length <= 0:
        raise ValueError(f"Invalid EgoDex packaged length: {length}")
    camera_to_world = camera_to_world[first_frame : first_frame + length]
    if camera_to_world.shape[0] != length:
        raise ValueError(
            f"EgoDex raw camera slice has {camera_to_world.shape[0]} frames, expected {length}: "
            f"{source_h5} offset={first_frame}"
        )
    world_to_camera = np.linalg.inv(camera_to_world).astype(np.float32)

    try:
        import torch

        if isinstance(sample.get("T_w2c"), torch.Tensor):
            sample["T_w2c_raw"] = torch.from_numpy(world_to_camera)
        else:
            sample["T_w2c_raw"] = world_to_camera
    except ImportError:
        sample["T_w2c_raw"] = world_to_camera
    meta["raw_h5_path"] = str(source_h5)
    meta["raw_camera_source"] = "transforms/camera:c2w_inverted"
    return True


def prepare_egodex_missing_kp2d(sample: dict[str, Any]) -> bool:
    """Add the masked structural kp2d input required by older checkpoints.

    EgoDex v5 intentionally marks 2D observations unavailable. Some model
    configurations still list ``kp2d`` in their input schema and therefore
    require the tensor to exist even when ``has_2d_mask`` is false. A zero
    confidence channel is essential here: it also keeps the derived wrist
    condition masked instead of leaking projected 3D-joint GT to the model.
    """
    meta = sample.get("meta")
    dataset_id = (
        str(meta.get("dataset_id", "")).lower() if isinstance(meta, dict) else ""
    )
    if dataset_id != "egodex" or sample.get("kp2d") is not None:
        return False

    length = int(sample.get("length", 0))
    if length <= 0:
        raise ValueError(f"Invalid EgoDex packaged length: {length}")
    shape = (length, 2, 21, 3)
    try:
        import torch

        if isinstance(sample.get("joints_3d_c"), torch.Tensor):
            sample["kp2d"] = torch.zeros(shape, dtype=torch.float32)
            has_2d_mask: Any = torch.zeros(length, dtype=torch.bool)
        else:
            sample["kp2d"] = np.zeros(shape, dtype=np.float32)
            has_2d_mask = np.zeros(length, dtype=bool)
    except ImportError:
        sample["kp2d"] = np.zeros(shape, dtype=np.float32)
        has_2d_mask = np.zeros(length, dtype=bool)

    condition_mask = sample.setdefault("condition_mask", {})
    condition_mask["has_2d_mask"] = has_2d_mask
    if isinstance(meta, dict):
        meta["kp2d_source"] = "missing_placeholder_zero_confidence"
    return True


def override_bbox_from_sample(
    sample: dict[str, Any], bbox_sample_path: Path
) -> dict[str, Any]:
    """Return ``sample`` with bbox data replaced from another sample/H5 file.

    Image-attached HOT3D H5 files carry ``meta/img_paths`` required by image
    baselines, whereas the selected HOT3D reference package is the source of
    truth for ``bbx_xys`` (v4 by default). This helper intentionally replaces
    only bbox-related data, preserving images, GT geometry, and image metadata
    from ``sample``.
    """
    bbox_source = load_eval_sample(bbox_sample_path)
    if "bbx_xys" not in bbox_source:
        raise KeyError(f"{bbox_sample_path} has no bbx_xys")
    if "bbx_xys" not in sample:
        raise KeyError("Target sample has no bbx_xys")

    target_bbox = np.asarray(sample["bbx_xys"])
    source_bbox = np.asarray(bbox_source["bbx_xys"])
    if target_bbox.shape != source_bbox.shape:
        raise ValueError(
            f"bbox shape mismatch: target={target_bbox.shape}, "
            f"source={source_bbox.shape} ({bbox_sample_path})"
        )

    sample["bbx_xys"] = source_bbox
    mask = sample.setdefault("mask", {})
    source_mask = bbox_source.get("mask")
    if isinstance(source_mask, dict) and "has_bbx_mask" in source_mask:
        bbox_mask = np.asarray(source_mask["has_bbx_mask"], dtype=bool)
    else:
        bbox_mask = np.isfinite(source_bbox).all(axis=-1) & (source_bbox[..., 2] > 0)
    if bbox_mask.shape != source_bbox.shape[:2]:
        raise ValueError(
            f"Invalid has_bbx_mask shape {bbox_mask.shape} in {bbox_sample_path}; "
            f"expected {source_bbox.shape[:2]}"
        )
    mask["has_bbx_mask"] = bbox_mask
    sample["bbox_sample_path"] = str(bbox_sample_path)
    return sample


GT_GEOMETRY_KEYS = (
    "mano_params_c",
    "mano_params_w",
    "joints_3d_c",
    "joints_3d_w",
    "joint_confidence",
)
GT_MASK_KEYS = ("hand_valid_mask", "joint_valid_mask", "has_mano")
GT_METADATA_KEYS = (
    "dataset_schema_version",
    "hot3d_left_beta_refit_beta_field",
    "hot3d_left_beta_refit_complete",
    "hot3d_left_beta_refit_mapping_sha256",
    "hot3d_left_beta_refit_schema",
    "hot3d_left_beta_refit_shape_key",
    "hot3d_left_gt_convention",
    "hot3d_v7_schema",
)


def override_gt_from_sample(
    sample: dict[str, Any], gt_sample_path: Path
) -> dict[str, Any]:
    """Replace evaluation GT while preserving image/camera inputs and bbox data.

    Image baselines need the image-attached H5 as their inference source, but a
    corrected reference package may own the authoritative MANO geometry and
    validity masks.  Bboxes are deliberately untouched here so detector and
    GT-box protocols can apply their own overlay afterwards.
    """

    gt_source = load_eval_sample(gt_sample_path)
    target_length = int(sample.get("length", 0))
    source_length = int(gt_source.get("length", 0))
    if target_length <= 0 or source_length <= 0 or target_length != source_length:
        raise ValueError(
            f"GT length mismatch: target={target_length}, source={source_length} "
            f"({gt_sample_path})"
        )

    target_join_key = str(sample.get("join_key", ""))
    source_join_key = str(gt_source.get("join_key", ""))
    if target_join_key and source_join_key and target_join_key != source_join_key:
        raise ValueError(
            f"GT join_key mismatch: target={target_join_key!r}, "
            f"source={source_join_key!r} ({gt_sample_path})"
        )

    if not any(key in gt_source for key in ("mano_params_c", "joints_3d_c")):
        raise KeyError(f"{gt_sample_path} has no camera-coordinate hand GT")

    for key in GT_GEOMETRY_KEYS:
        sample.pop(key, None)
        if key in gt_source:
            sample[key] = gt_source[key]

    # Carry the selected HOT3D GT convention with the override.  Popping every
    # known convention key also prevents stale v7 metadata from surviving a
    # refit override (or stale refit metadata from surviving a v7 override).
    for key in GT_METADATA_KEYS:
        sample.pop(key, None)
        if key in gt_source:
            sample[key] = gt_source[key]

    mask = sample.setdefault("mask", {})
    if not isinstance(mask, dict):
        raise TypeError("Target sample mask must be a mapping")
    source_mask = gt_source.get("mask")
    if not isinstance(source_mask, dict):
        raise KeyError(f"{gt_sample_path} has no GT mask group")
    for key in GT_MASK_KEYS:
        mask.pop(key, None)
        if key in source_mask:
            mask[key] = source_mask[key]
    if "hand_valid_mask" not in mask:
        raise KeyError(f"{gt_sample_path} has no mask/hand_valid_mask")

    sample["gt_sample_path"] = str(gt_sample_path)
    return sample
