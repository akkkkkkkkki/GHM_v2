from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.utils import compute_cam_angvel, compute_cam_tvel, get_R_c2gv, normalize_T_w2c


DEFAULT_EGODEX_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/egodex-clips") # 修改了，暂时先用这些

HAND_SIDES = ("left", "right")
SIDE_TO_INDEX = {"left": 0, "right": 1}

EGODEX_JOINT_NAMES = [
    "Hand",
    "ThumbKnuckle",
    "ThumbIntermediateBase",
    "ThumbIntermediateTip",
    "ThumbTip",
    "IndexFingerKnuckle",
    "IndexFingerIntermediateBase",
    "IndexFingerIntermediateTip",
    "IndexFingerTip",
    "MiddleFingerKnuckle",
    "MiddleFingerIntermediateBase",
    "MiddleFingerIntermediateTip",
    "MiddleFingerTip",
    "RingFingerKnuckle",
    "RingFingerIntermediateBase",
    "RingFingerIntermediateTip",
    "RingFingerTip",
    "LittleFingerKnuckle",
    "LittleFingerIntermediateBase",
    "LittleFingerIntermediateTip",
    "LittleFingerTip",
]


def _import_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "EgoDexDataset requires h5py. Install it in the active training "
            "environment, for example `pip install h5py` or `conda install h5py`."
        ) from exc
    return h5py


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode_attr(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_str_attr(attrs, key: str, default: str = "") -> str:
    value = _decode_attr(attrs.get(key, default))
    if value is None:
        return default
    return str(value)


def _as_int_attr(attrs, key: str) -> int | None:
    value = attrs.get(key)
    if value is None:
        return None
    value = _decode_attr(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_annotated_hands(object_attr: str) -> set[str] | None:
    lowered = object_attr.lower()
    if "hand:both" in lowered or "hand:left+right" in lowered or "hand:right+left" in lowered:
        return {"left", "right"}
    if "hand:right" in lowered:
        return {"right"}
    if "hand:left" in lowered:
        return {"left"}
    return None


def _prefixed_joint_name(side: str, joint_name: str) -> str:
    return f"{side}{joint_name}"


def _read_transforms_group(group, key: str) -> torch.Tensor:
    if key not in group:
        raise KeyError(f"Missing EgoDex transform key: transforms/{key}")
    value = torch.as_tensor(group[key][:], dtype=torch.float32)
    if value.ndim != 3 or value.shape[-2:] != (4, 4):
        raise RuntimeError(
            f"Unexpected transforms/{key} shape: {tuple(value.shape)}; expected (F, 4, 4)."
        )
    return value


def _read_confidence(conf_group, key: str, length: int) -> torch.Tensor:
    if conf_group is None or key not in conf_group:
        return torch.ones(length, dtype=torch.float32)
    value = torch.as_tensor(conf_group[key][:], dtype=torch.float32)
    if value.ndim != 1 or int(value.shape[0]) != length:
        raise RuntimeError(
            f"Unexpected confidences/{key} shape: {tuple(value.shape)}; expected ({length},)."
        )
    return value


def _transform_points(T: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    R = T[:, None, :3, :3]
    t = T[:, None, :3, 3]
    return torch.matmul(R, points[..., None]).squeeze(-1) + t


class EgoDexDataset(Dataset):
    """
    Direct reader for EgoDex hdf5 sequences.

    EgoDex provides tracked hand joints, not MANO parameters. This adapter
    zero-fills MANO fields so the current model code can still build a batch,
    and exposes real supervision through `joints_3d_c` / `joints_3d_w`.
    """

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_EGODEX_ROOT,
        mode: str = "reconstruction",
        split: str | None = None,
        dataset_name: str = "egodex",
        max_frames: int | None = None,
        confidence_threshold: float = 0.2,
        use_annotated_hand: bool = True,
        camera_transform: str = "c2w",
        gravity_vec: tuple[float, float, float] = (0.0, -1.0, 0.0),
        include_dummy_img_features: bool = True,
        depth_source: str = "da3",
        depth_root: str | None = None,
        enable_depth_alignment: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.package_split = split
        self.dataset_name = dataset_name
        self.max_frames = int(max_frames) if max_frames is not None else None
        self.confidence_threshold = float(confidence_threshold)
        self.use_annotated_hand = bool(use_annotated_hand)
        self.camera_transform = camera_transform
        self.gravity_vec = torch.tensor(gravity_vec, dtype=torch.float32)
        self.include_dummy_img_features = bool(include_dummy_img_features)
        self.depth_source = depth_source
        self.depth_root = Path(depth_root) if depth_root is not None else None
        self.enable_depth_alignment = bool(enable_depth_alignment)

        if self.camera_transform not in {"c2w", "w2c"}:
            raise ValueError(
                f"camera_transform must be 'c2w' or 'w2c', got {self.camera_transform!r}."
            )

        self.files = self._discover_files(self.data_dir)
        if not self.files:
            raise RuntimeError(f"No EgoDex .hdf5 files found under {self.data_dir}")

    @staticmethod
    def _discover_files(data_dir: Path) -> list[Path]:
        if data_dir.is_file():
            if data_dir.suffix.lower() in {".h5", ".hdf5"}:
                return [data_dir]
            raise RuntimeError(f"EgoDex data file must be .h5/.hdf5: {data_dir}")

        patterns = ["*.hdf5", "*.h5", "*/*.hdf5", "*/*.h5", "part*/*/*.hdf5", "part*/*/*.h5"]
        files: set[Path] = set()
        for pattern in patterns:
            files.update(data_dir.glob(pattern))
        return sorted(path for path in files if path.is_file())

    def __len__(self) -> int:
        return len(self.files)

    def get_cache_file_ids(self) -> list[str]:
        ids = []
        for path in self.files:
            try:
                ids.append(str(path.relative_to(self.data_dir)))
            except ValueError:
                ids.append(str(path))
        return ids

    def get_sequence_lengths(self) -> list[int]:
        cached = getattr(self, "_cached_sequence_lengths", None)
        if cached is not None:
            return cached

        h5py = _import_h5py()
        lengths: list[int] = []
        for path in self.files:
            with h5py.File(path, "r") as f:
                lengths.append(int(f["transforms/camera"].shape[0]))
        self._cached_sequence_lengths = lengths
        return lengths

    @staticmethod
    def _uniform_indices_keep_first(length: int, max_frames: int) -> torch.Tensor:
        if length <= max_frames:
            return torch.arange(length, dtype=torch.long)
        if max_frames <= 1:
            return torch.zeros(1, dtype=torch.long)
        tail = torch.linspace(1, length - 1, steps=max_frames - 1, dtype=torch.float32).long()
        return torch.cat([torch.zeros(1, dtype=torch.long), tail], dim=0)

    @staticmethod
    def _index_first_dim(value: Any, frame_indices: torch.Tensor, original_length: int):
        if not torch.is_tensor(value) or value.ndim == 0:
            return value
        if int(value.shape[0]) != original_length:
            return value
        return value.index_select(0, frame_indices)

    def _downsample_sample(self, sample: dict[str, Any]) -> None:
        if self.max_frames is None:
            return
        original_length = int(sample["length"])
        if original_length <= self.max_frames:
            return

        frame_indices = self._uniform_indices_keep_first(original_length, self.max_frames)
        sequence_keys = [
            "T_w2c",
            "R_c2gv",
            "bbx_xys",
            "cam_angvel",
            "cam_tvel",
            "kp2d",
            "f_imgseq",
            "joints_3d_c",
            "joints_3d_w",
            "joint_confidence",
        ]
        for key in sequence_keys:
            if key in sample:
                sample[key] = self._index_first_dim(sample[key], frame_indices, original_length)

        for mano_key in ("mano_params_c", "mano_params_w"):
            for param_key, value in sample[mano_key].items():
                sample[mano_key][param_key] = self._index_first_dim(
                    value,
                    frame_indices,
                    original_length,
                )

        for mask_key in ["has_img_mask", "hand_valid_mask", "joint_valid_mask"]:
            value = sample.get("mask", {}).get(mask_key)
            if value is not None:
                sample["mask"][mask_key] = self._index_first_dim(
                    value,
                    frame_indices,
                    original_length,
                )

        for cond_key in ["has_2d_mask", "has_cam_mask", "has_scene_mask"]:
            value = sample.get("condition_mask", {}).get(cond_key)
            if value is not None:
                sample["condition_mask"][cond_key] = self._index_first_dim(
                    value,
                    frame_indices,
                    original_length,
                )

        sample["length"] = int(frame_indices.numel())

    def _read_camera(self, f) -> torch.Tensor:
        T_camera = _read_transforms_group(f["transforms"], "camera")
        if self.camera_transform == "c2w":
            return torch.linalg.inv(T_camera)
        return T_camera

    def _read_hand_joints(self, f, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        transforms = f["transforms"]
        confidences = f.get("confidences")

        joints_w = torch.zeros(length, 2, len(EGODEX_JOINT_NAMES), 3, dtype=torch.float32)
        joint_conf = torch.zeros(length, 2, len(EGODEX_JOINT_NAMES), dtype=torch.float32)

        for side in HAND_SIDES:
            side_idx = SIDE_TO_INDEX[side]
            for joint_idx, joint_name in enumerate(EGODEX_JOINT_NAMES):
                key = _prefixed_joint_name(side, joint_name)
                if key not in transforms:
                    continue
                T_joint = _read_transforms_group(transforms, key)
                joints_w[:, side_idx, joint_idx] = T_joint[:, :3, 3]
                joint_conf[:, side_idx, joint_idx] = _read_confidence(confidences, key, length)

        return joints_w, joint_conf

    def _build_valid_masks(
        self,
        f,
        length: int,
        joint_conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        object_attr = _as_str_attr(f.attrs, "object", "")
        annotated_hands = _parse_annotated_hands(object_attr) if self.use_annotated_hand else None

        # Keep EgoDex confidence as data, but do not use it for masks yet.
        # This makes the first adapter pass less destructive: all annotated
        # hand joints remain available to downstream code, and later loss code
        # can decide how to use `joint_confidence`.
        #
        # If we want strict confidence filtering later, restore this line:
        # joint_valid_mask = joint_conf >= self.confidence_threshold
        joint_valid_mask = torch.ones(length, 2, len(EGODEX_JOINT_NAMES), dtype=torch.bool)
        hand_valid_mask = torch.zeros(length, 2, dtype=torch.bool)
        for side in HAND_SIDES:
            side_idx = SIDE_TO_INDEX[side]
            if annotated_hands is not None and side not in annotated_hands:
                joint_valid_mask[:, side_idx] = False
                continue

            # If we want strict confidence filtering later, restore these lines:
            # hand_conf = _read_confidence(confidences, f"{side}Hand", length)
            # hand_valid_mask[:, side_idx] = hand_conf >= self.confidence_threshold
            hand_valid_mask[:, side_idx] = True
            joint_valid_mask[:, side_idx] &= hand_valid_mask[:, side_idx, None]

        return hand_valid_mask, joint_valid_mask

    def _caption_from_attrs(self, attrs) -> tuple[str, bool]:
        which_description = _as_int_attr(attrs, "which_llm_description")

        if which_description == 2:
            caption = _as_str_attr(attrs, "llm_description2", "")
        else:
            caption = _as_str_attr(attrs, "llm_description", "")

        caption = caption.strip()
        return caption, bool(caption.strip())

    def _meta_from_path(self, path: Path, attrs) -> dict[str, Any]:
        task = _as_str_attr(attrs, "task", path.parent.name)
        part = path.parent.parent.name if path.parent.parent.name.startswith("part") else ""
        return {
            "dataset_id": "egodex_raw",
            "part": part,
            "task": task,
            "sequence_name": path.stem,
            "source_file": str(path),
            "session_name": _as_str_attr(attrs, "session_name", ""),
            "object": _as_str_attr(attrs, "object", ""),
            "environment": _as_str_attr(attrs, "environment", ""),
            "llm_type": _as_str_attr(attrs, "llm_type", ""),
        }

    def _dummy_mano_params(self, length: int) -> dict[str, torch.Tensor]:
        return {
            "pose": torch.zeros(length, 2, 45, dtype=torch.float32),
            "shape": torch.zeros(length, 2, 10, dtype=torch.float32),
            "global_orient": torch.zeros(length, 2, 3, dtype=torch.float32),
            "transl": torch.zeros(length, 2, 3, dtype=torch.float32),
        }

    @staticmethod
    def get_camera_intrinsics(f) -> np.ndarray | None:
        """
        Extract camera intrinsics from HDF5 file.

        Tries both 'camera/intrinsic' and 'camera' -> 'intrinsic' paths.

        Returns:
            (3, 3) camera intrinsic matrix K, or None if not found
        """
        try:
            # Try direct path
            if "camera" in f and "intrinsic" in f["camera"]:
                K = np.array(f["camera"]["intrinsic"][:], dtype=np.float32)
                if K.shape == (3, 3):
                    return K

            # Try alternative path
            if "camera/intrinsic" in f:
                K = np.array(f["camera/intrinsic"][:], dtype=np.float32)
                if K.shape == (3, 3):
                    return K
        except Exception:
            pass

        return None

    def get_depth(self, file_path: Path) -> np.ndarray | None:
        """
        Read depth file for a specific frame.

        Depth files are stored in {depth_root}/part{N}/{task_name}/{sequence_stem}/frame_{frame_idx:05d}.npy

        Args:
            file_path: path to the HDF5 sequence file
            frame_idx: frame index to load

        Returns:
            (H, W) depth map, or None if not found
        """
        if self.depth_root is None:
            return None

        try:
            # Parse path: /path/to/part{N}/{task_name}/{sequence_name}.hdf5
            sequence_stem = file_path.stem  # e.g., "0_0"
            task_name = file_path.parent.name  # e.g., "task_name"
            part_name = file_path.parent.parent.name  # e.g., "part1"

            # Construct depth file path
            # Try both naming conventions: frame_XXXXX.npy and color_XXXXX.npy
            depth_dir = self.depth_root / part_name / task_name

            depth_file_patterns = [
                depth_dir / f"{sequence_stem}.npy",
            ]

            for depth_file in depth_file_patterns:
                if depth_file.exists():
                    depth = np.load(depth_file)
                    return depth.astype(np.float32)

        except Exception:
            pass

        return None

    @staticmethod
    def get_video_size(file_path: Path) -> tuple[int, int] | None:
        """
        Read the same-name MP4 size as (width, height).

        EgoDex intrinsics are in the original RGB/video pixel coordinate system,
        while DA3/MOGE depth files may be saved at a resized resolution.
        """
        mp4_candidates = [file_path.with_suffix(".mp4"), file_path.with_suffix(".MP4")]
        mp4_path = next((path for path in mp4_candidates if path.exists()), None)
        if mp4_path is None:
            return None

        try:
            import cv2  # type: ignore
        except ImportError:
            return None

        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            return None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if width <= 0 or height <= 0:
            return None
        return width, height

    @staticmethod
    def scale_intrinsics_to_depth(
        K: np.ndarray,
        depth_shape: tuple[int, int],
        rgb_size: tuple[int, int] | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Scale RGB intrinsics into the depth-map pixel coordinate system.

        This assumes the depth map was produced by a direct resize of the RGB
        frame, with no crop, padding, or letterboxing.
        """
        depth_h, depth_w = int(depth_shape[0]), int(depth_shape[1])
        info: dict[str, Any] = {
            "depth_size": [depth_w, depth_h],
            "rgb_size": list(rgb_size) if rgb_size is not None else None,
            "intrinsics_scaled_to_depth": False,
            "scale_x": 1.0,
            "scale_y": 1.0,
        }

        if rgb_size is None:
            warnings.warn(
                "Could not infer EgoDex RGB/video size; using original K for depth "
                "alignment. Projection can be wrong if depth resolution differs.",
                RuntimeWarning,
                stacklevel=2,
            )
            return K.copy(), info

        rgb_w, rgb_h = rgb_size
        if rgb_w <= 0 or rgb_h <= 0:
            return K.copy(), info

        scale_x = depth_w / float(rgb_w)
        scale_y = depth_h / float(rgb_h)

        K_depth = K.copy()
        K_depth[0, 0] *= scale_x
        K_depth[1, 1] *= scale_y
        K_depth[0, 2] *= scale_x
        K_depth[1, 2] *= scale_y

        info.update(
            {
                "intrinsics_scaled_to_depth": bool(
                    depth_w != rgb_w or depth_h != rgb_h
                ),
                "scale_x": float(scale_x),
                "scale_y": float(scale_y),
            }
        )
        return K_depth, info

    def _align_depth_for_sequence(
        self,
        depth_map: np.ndarray,
        joints_3d_c: torch.Tensor,
        K: np.ndarray,
    ) -> dict[str, Any]:
        """
        Align a single depth map to joints for one frame.

        Args:
            depth_map: (H, W) metric depth
            joints_3d_c: (2, 21, 3) joints in camera coordinates
            K: (3, 3) camera intrinsic matrix in depth-map pixel coordinates

        Returns:
            dict with aligned_depth, scale, success, etc.
        """
        joints_3d_c_np = joints_3d_c.cpu().numpy()
        from dataset.align_utils import align_depth_to_joints

        result = align_depth_to_joints(
            metric_depth=depth_map,
            joints_3d_c=joints_3d_c_np,
            K=K,
            H=depth_map.shape[0],
            W=depth_map.shape[1],
            min_valid_joints=5,
            outlier_threshold=0.3,
            use_robust_estimation=True,
        )

        return result

    def __getitem__(self, index: int) -> dict[str, Any]:
        h5py = _import_h5py()
        path = self.files[index]
        with h5py.File(path, "r") as f:
            T_w2c_raw = self._read_camera(f)
            length = int(T_w2c_raw.shape[0])

            joints_3d_w, joint_conf = self._read_hand_joints(f, length)
            joints_3d_c = _transform_points(T_w2c_raw, joints_3d_w.reshape(length, -1, 3))
            joints_3d_c = joints_3d_c.reshape_as(joints_3d_w)

            hand_valid_mask, joint_valid_mask = self._build_valid_masks(f, length, joint_conf)
            caption, has_text = self._caption_from_attrs(f.attrs)
            meta = self._meta_from_path(path, f.attrs)

            # Read camera intrinsics if available
            K = self.get_camera_intrinsics(f)

        normed_T_w2c = normalize_T_w2c(T_w2c_raw)
        gravity_vec = self.gravity_vec.clone()
        sample: dict[str, Any] = {
            "length": length,
            "mode": self.mode,
            "caption": caption,
            "has_text": has_text,
            "meta": meta,
            "join_key": str(path),
            "source_file": str(path),
            "mano_params_c": self._dummy_mano_params(length),
            "mano_params_w": self._dummy_mano_params(length),
            "joints_3d_c": joints_3d_c,
            "joints_3d_w": joints_3d_w,
            "joint_confidence": joint_conf,
            "R_c2gv": get_R_c2gv(T_w2c_raw[:, :3, :3], axis_gravity_in_w=gravity_vec),
            "gravity_vec": gravity_vec,
            "T_w2c": normed_T_w2c,
            "cam_angvel": compute_cam_angvel(normed_T_w2c[:, :3, :3]),
            "cam_tvel": compute_cam_tvel(normed_T_w2c[:, :3, 3]),
            "kp2d": torch.zeros(length, 2, 21, 2, dtype=torch.float32),
            "bbx_xys": torch.zeros(length, 2, 3, dtype=torch.float32),
            "K_fullimg": torch.eye(3, dtype=torch.float32),
            "mask": {
                "valid": True,
                "has_text": has_text,
                "has_mano": False,
                "has_joint3d": True,
                "has_2d": False,
                "has_cam": True,
                "has_img_mask": torch.zeros(length, dtype=torch.bool),
                "hand_valid_mask": hand_valid_mask,
                "joint_valid_mask": joint_valid_mask,
            },
            "condition_mask": {
                "has_2d_mask": torch.zeros(length, dtype=torch.bool),
                "has_cam_mask": torch.ones(length, dtype=torch.bool),
                "has_scene_mask": torch.zeros(length, dtype=torch.bool),
            },
        }

        if self.include_dummy_img_features:
            sample["f_imgseq"] = torch.zeros(length, 2, 1024, dtype=torch.float32)

        # Add camera intrinsics to sample
        if K is not None:
            sample["K_fullimg"] = torch.from_numpy(K).float()

        # Depth alignment (optional)
        if self.enable_depth_alignment and K is not None and self.depth_root is not None:
            from dataset.align_utils import build_aligned_xyz_map, prepare_alignment_depth

            # For now, we only align the first frame as a proof of concept
            # In production, you might want to align all frames
            depth_frame_idx = 0 # TODO egodex也有需要调整第一帧的
            depth_map = self.get_depth(path)

            if depth_map is not None:
                # Prepare depth for alignment
                metric_depth, source_xyz_map = prepare_alignment_depth(depth_map, self.depth_source)
                K_depth, depth_intr_info = self.scale_intrinsics_to_depth(
                    K,
                    metric_depth.shape[:2],
                    self.get_video_size(path),
                )

                # Align to joints of the first frame
                align_result = self._align_depth_for_sequence(
                    metric_depth,
                    joints_3d_c[depth_frame_idx],
                    K_depth,
                )

                if align_result["success"]:
                    K_depth = torch.as_tensor(K_depth, dtype=torch.float32)
                    # Build xyz map from aligned depth
                    xyz_map = build_aligned_xyz_map(
                        align_result["aligned_depth"],
                        K_depth,
                        self.depth_source,
                        source_xyz_map=source_xyz_map,
                        scale=align_result["scale"],
                        is_minimeter=False,
                    )

                    # Store in sample (as a single-frame sequence for now)
                    # Shape: (1, H, W, 3)
                    sample["xyzmap"] = xyz_map.unsqueeze(0)
                    sample["K_depth"] = K_depth
                    sample["depth_alignment_info"] = {
                        "scale": align_result["scale"],
                        "num_valid_joints": align_result["num_valid_joints"],
                        "mean_error_mm": align_result.get("mean_error_mm", np.nan),
                        "median_error_mm": align_result.get("median_error_mm", np.nan),
                        **depth_intr_info,
                    }

        self._downsample_sample(sample)
        return sample
