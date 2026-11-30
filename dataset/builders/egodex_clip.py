"""
EgoDex: Preprocessing package builder for EgoDex datasets.

Reads EgoDex HDF5 sequences, adjusts first frame for hand visibility,
aligns depth, and exports .pt packages for HandDataset.
"""

from __future__ import annotations

import os
import csv
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any
import h5py

import numpy as np
import torch

from dataset.utils import compute_cam_angvel, compute_cam_tvel, get_R_c2gv, normalize_T_w2c
from third_party.HandInfra.lib.utils.transform import persp_project, get_annot_center, get_annot_scale

from .egodex import (
    DEFAULT_EGODEX_ROOT,
    EGODEX_JOINT_NAMES,
    HAND_SIDES,
    SIDE_TO_INDEX,
    _as_str_attr,
    _import_h5py,
    _prefixed_joint_name,
    _read_confidence,
    _read_transforms_group,
    _transform_points,
)


DEFAULT_DA3_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/egodex")
DEFAULT_PACKAGE_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_h5/egodex")
DEFAULT_HAMER_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer/egodex")


class EgoDex:
    """EgoDex clip package builder for gen_hand.

    Reads EgoDex HDF5 sequences, adjusts first frame for hand visibility,
    optionally aligns depth, and exports .pt packages for HandDataset.
    """

    def __init__(self, cfg, export_packages: bool = False):
        self.cfg = cfg
        self.name = "EGODEX"
        self.data_root = Path(cfg.get("DATA_ROOT", DEFAULT_EGODEX_ROOT))
        self.depth_root = Path(cfg.get("DEPTH_ROOT", DEFAULT_DA3_ROOT)) if cfg.get("DEPTH_ROOT") else None
        self.depth_source = cfg.get("DEPTH_SOURCE", "da3")
        self.export_packages = export_packages
        if export_packages:
            export_root = cfg.get("EXPORT_ROOT", DEFAULT_PACKAGE_ROOT)
            if export_root is None:
                export_root = DEFAULT_PACKAGE_ROOT
            self.export_root = Path(export_root) / cfg.get("DATA_SPLIT")
            self.export_root.mkdir(parents=True, exist_ok=True)
        else:
            self.export_root = None

        # HaMeR input export directory
        self.export_hamer_input_dir = Path(cfg.get("EXPORT_HAMER_INPUT_DIR", "")) if cfg.get("EXPORT_HAMER_INPUT_DIR") else None

        # HaMeR features root (for loading f_imgseq)
        self.hamer_root = Path(cfg.get("HAMER_ROOT", DEFAULT_HAMER_ROOT)) if cfg.get("HAMER_ROOT") else DEFAULT_HAMER_ROOT

        self.min_ratio = cfg.get("FIRST_FRAME_MIN_RATIO", 0.5)
        self.max_search = cfg.get("FIRST_FRAME_MAX_SEARCH", 50)
        self.camera_transform = cfg.get("CAMERA_TRANSFORM", "c2w")
        if self.camera_transform not in {"c2w", "w2c"}:
            raise ValueError(
                f"CAMERA_TRANSFORM must be 'c2w' or 'w2c', got {self.camera_transform!r}"
            )
        self.enable_depth_alignment = bool(cfg.get("ENABLE_DEPTH_ALIGNMENT", False))
        self.min_motion_frames = int(cfg.get("MIN_MOTION_FRAMES", 60))

        # Cache settings
        self.use_cache = bool(cfg.get("USE_CACHE", True))
        self.rebuild_cache = bool(cfg.get("REBUILD_CACHE", False))

        # First frame adjustment offsets: file_idx -> offset, -1 means removed.
        self.first_frame_offsets: dict[int, int] = {}

        # Text encoding
        self.text_model = None
        self.tokenizer = None
        self.text_max_len = int(cfg.get("TEXT_MAX_LEN", 64))
        if cfg.get("ENABLE_TEXT_ENCODING", False):
            self._load_text_encoder(cfg.get("TEXT_MODEL_NAME", "t5-small"))

        # Discover files
        self.files = self._discover_files(self.data_root)
        if not self.files:
            raise RuntimeError(f"No EgoDex HDF5 files found under {self.data_root}")

        # Adjust first frames
        self._adjust_first_frames()

    def _load_text_encoder(self, model_name: str):
        """Load T5 text encoder for captions."""
        try:
            from transformers import T5EncoderModel, T5Tokenizer
        except ImportError:
            print("[EgoDex] transformers not available, text encoding disabled")
            return

        device = torch.device("cpu")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.text_model = T5EncoderModel.from_pretrained(model_name)
        self.text_model.eval().to(device)

    @torch.no_grad()
    def _encode_texts(self, texts: list[str]) -> torch.Tensor | None:
        """Encode text list to embeddings."""
        if not texts or self.text_model is None:
            return None

        encoded = self.tokenizer.batch_encode_plus(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=self.text_max_len,
            truncation=True,
        )
        input_ids = encoded.input_ids.to(self.text_model.device)
        attn_mask = encoded.attention_mask.to(self.text_model.device)
        output = self.text_model(input_ids=input_ids, attention_mask=attn_mask)
        text_embed = output.last_hidden_state[:, :self.text_max_len].detach()
        text_embed = text_embed * attn_mask[:, :self.text_max_len].unsqueeze(-1)
        return text_embed.cpu()

    @staticmethod
    def _discover_files(data_dir: Path) -> list[Path]:
        """Discover all EgoDex HDF5 files."""
        if data_dir.is_file():
            if data_dir.suffix.lower() in {".h5", ".hdf5"}:
                return [data_dir]
            raise RuntimeError(f"EgoDex data file must be .h5/.hdf5: {data_dir}")

        patterns = ["*.hdf5", "*.h5", "*/*.hdf5", "*/*.h5", "part*/*/*.hdf5", "part*/*/*.h5"]
        files: set[Path] = set()
        for pattern in patterns:
            files.update(data_dir.glob(pattern))
        return sorted(path for path in files if path.is_file())

    def _relative_sequence_path(self, path: Path) -> Path:
        if self.data_root.is_file():
            return Path(path.name)
        try:
            return path.relative_to(self.data_root)
        except ValueError:
            return Path(path.name)

    def _build_cache_path(self) -> Path:
        """Build cache path based on data_root and parameters."""
        cache_idtf_dict = {
            "cache_type": "first_frame",
            "version": 3,
            "data_root": str(self.data_root.resolve()),
            "min_ratio": self.min_ratio,
            "max_search": self.max_search,
            "camera_transform": self.camera_transform,
        }
        cache_idtf_raw = json.dumps(cache_idtf_dict, sort_keys=True)
        cache_idtf = hashlib.md5(cache_idtf_raw.encode("utf-8")).hexdigest()
        cache_path = Path("common") / "cache" / self.name / f"{cache_idtf}_first_frame.pkl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return cache_path

    def _load_cache(self, cache_path: Path) -> bool:
        """Load first frame offsets from cache. Returns True if cache loaded."""
        if not self.use_cache or self.rebuild_cache or not cache_path.exists():
            return False

        try:
            with cache_path.open("rb") as f:
                cached = pickle.load(f)
            self.first_frame_offsets = cached.get("first_frame_offsets", {})
            print(f"[EgoDex] loaded first frame cache: {cache_path}")
            return True
        except Exception as e:
            print(f"[EgoDex] failed to load cache: {e}")
            return False

    def _save_cache(self, cache_path: Path) -> None:
        """Save first frame offsets to cache."""
        if not self.use_cache:
            return

        try:
            with cache_path.open("wb") as f:
                pickle.dump(
                    {"first_frame_offsets": self.first_frame_offsets},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            print(f"[EgoDex] wrote first frame cache: {cache_path}")
        except Exception as e:
            print(f"[EgoDex] failed to save cache: {e}")

    def _adjust_first_frames(self):
        """Adjust all sequences to find valid first frames with hand visibility."""
        cache_path = self._build_cache_path()

        # Try to load from cache first
        if self._load_cache(cache_path):
            adjusted = sum(1 for v in self.first_frame_offsets.values() if v > 0)
            removed = sum(1 for v in self.first_frame_offsets.values() if v < 0)
            print(f"[EgoDex] Using cached first frame offsets: {len(self.first_frame_offsets)} sequences")
            print(f"Adjusted: {adjusted}, Removed: {removed}")
            print(f"{'='*70}\n")
            return

        print(f"\n{'='*70}")
        print(f"[EgoDex] Adjusting first frame hand visibility")
        print(f"Threshold: {self.min_ratio*100:.0f}%, Max search: {self.max_search} frames")

        adjusted_count = 0
        removed_count = 0

        for file_idx, path in enumerate(self.files):
            offset = self._find_valid_first_frame(path)
            if offset is not None:
                if offset > 0:
                    adjusted_count += 1
                self.first_frame_offsets[file_idx] = offset
            else:
                removed_count += 1
                self.first_frame_offsets[file_idx] = -1

        print(f"Original sequences: {len(self.files)}")
        print(f"Adjusted: {adjusted_count}, Removed: {removed_count}")
        print(f"{'='*70}\n")

        # Save to cache
        self._save_cache(cache_path)

    def _find_valid_first_frame(self, path: Path) -> int | None:
        """Find the first frame where hand has sufficient visibility inside image."""
        h5py = _import_h5py()

        with h5py.File(path, "r") as f:
            length = int(f["transforms/camera"].shape[0])

        # Get video size for bbox ratio computation
        rgb_size = self._get_video_size(path)
        if rgb_size is not None:
            W, H = rgb_size
        else:
            H, W = 1080, 1920

        search_end = min(self.max_search, length)

        for frame_offset in range(search_end):
            for side in HAND_SIDES:
                bbox_info = self._compute_frame_bbox(path, frame_offset, side)
                if bbox_info is not None:
                    cx, cy, scale = bbox_info
                    ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W)
                    if ratio >= self.min_ratio:
                        return frame_offset

        return None

    def _compute_frame_bbox(self, path: Path, frame_offset: int, side: str) -> tuple | None:
        """Compute hand bounding box for a specific frame."""
        h5py = _import_h5py()

        with h5py.File(path, "r") as f:
            # Read camera transform
            T_w2c = self._read_camera_w2c(f)[frame_offset]
            R_c = T_w2c[:3, :3].numpy()
            t_c = T_w2c[:3, 3].numpy()

            # Read joints in world coordinates
            joints_3d_w = []
            for joint_name in EGODEX_JOINT_NAMES:
                key = _prefixed_joint_name(side, joint_name)
                if key not in f["transforms"]:
                    return None
                T_joint = _read_transforms_group(f["transforms"], key)[frame_offset]
                joints_3d_w.append(T_joint[:3, 3].numpy())

            joints_3d_w = np.array(joints_3d_w, dtype=np.float32)

            # Transform to camera coordinates
            joints_3d_c = np.matmul(R_c, joints_3d_w.T).T + t_c
            if np.count_nonzero(joints_3d_c[:, 2] > 0) < 5:
                return None

            # Get camera intrinsics
            K = self._get_camera_intrinsics(f)
            if K is None:
                return None

        # Project to 2D
        kp_2d = persp_project(joints_3d_c, K)
        center = get_annot_center(kp_2d)
        scale = get_annot_scale(kp_2d, scale_factor=1.0)

        return center[0], center[1], scale

    def _read_camera_w2c(self, f) -> torch.Tensor:
        """Read EgoDex camera transforms as world-to-camera matrices.

        EgoDex raw HDF5 files store transforms/camera as camera-to-world by
        default, matching EgoDexDataset. Downstream projection and camera
        velocity code in this builder expects world-to-camera transforms.
        """
        T_camera = _read_transforms_group(f["transforms"], "camera")
        if self.camera_transform == "c2w":
            return torch.linalg.inv(T_camera)
        return T_camera

    @staticmethod
    def _get_camera_intrinsics(f) -> np.ndarray | None:
        """Extract camera intrinsics from HDF5 file."""
        try:
            if "camera" in f and "intrinsic" in f["camera"]:
                K = np.array(f["camera"]["intrinsic"][:], dtype=np.float32)
                if K.shape == (3, 3):
                    return K
            if "camera/intrinsic" in f:
                K = np.array(f["camera/intrinsic"][:], dtype=np.float32)
                if K.shape == (3, 3):
                    return K
        except Exception:
            pass
        return None

    @staticmethod
    def _get_video_size(file_path: Path) -> tuple[int, int] | None:
        """Get video dimensions from MP4 file."""
        mp4_candidates = [file_path.with_suffix(".mp4"), file_path.with_suffix(".MP4")]
        mp4_path = next((path for path in mp4_candidates if path.exists()), None)
        if mp4_path is None:
            return None

        try:
            import cv2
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

    def _get_video_path(self, hdf5_path: Path) -> Path | None:
        """Get the corresponding MP4 video path for an HDF5 file."""
        mp4_candidates = [hdf5_path.with_suffix(".mp4"), hdf5_path.with_suffix(".MP4")]
        return next((path for path in mp4_candidates if path.exists()), None)

    def _extract_video_frames(self, file_path: Path, offset: int, length: int) -> list[torch.Tensor]:
        """Extract frames from MP4 video starting at offset."""
        import cv2

        mp4_path = self._get_video_path(file_path)
        if mp4_path is None:
            return []

        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            return []

        try:
            # Seek to the offset frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset)

            frames = []
            for _ in range(length):
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(torch.as_tensor(frame_rgb, dtype=torch.uint8))

            return frames
        finally:
            cap.release()

    def _compute_bbx_from_joints_2d(self, joints_2d: np.ndarray, scale_factor: float = 1.5) -> list[float]:
        """Compute bounding box from 2D joint projections.

        Args:
            joints_2d: (N, 2) array of 2D joint coordinates
            scale_factor: scaling factor for the bbox (default 1.5)

        Returns:
            [cx, cy, scale] bounding box in center-scale format
        """
        if joints_2d is None or len(joints_2d) == 0:
            return [0.0, 0.0, 0.0]

        # Compute bounding box from all joint points
        x_min = np.min(joints_2d[:, 0])
        x_max = np.max(joints_2d[:, 0])
        y_min = np.min(joints_2d[:, 1])
        y_max = np.max(joints_2d[:, 1])

        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        w = x_max - x_min
        h = y_max - y_min
        scale = max(w, h) * scale_factor

        return [float(cx), float(cy), float(scale)]

    @staticmethod
    def compute_bbox_inside_ratio(cx: float, cy: float, scale: float, H: int, W: int, method: str = 'iou') -> float:
        """Compute how much of bbox is inside image.

        Args:
            cx, cy: bbox center
            scale: bbox size (side length)
            H, W: image height and width
            method: 'iou' or 'center'

        Returns:
            float: ratio in [0, 1]
        """
        if method == 'center':
            if 0 <= cx < W and 0 <= cy < H:
                return 1.0
            return 0.0

        # IoU method
        half = scale / 2.0
        bbox_left = cx - half
        bbox_right = cx + half
        bbox_top = cy - half
        bbox_bottom = cy + half

        intersect_left = max(0, bbox_left)
        intersect_right = min(W, bbox_right)
        intersect_top = max(0, bbox_top)
        intersect_bottom = min(H, bbox_bottom)

        if intersect_right <= intersect_left or intersect_bottom <= intersect_top:
            return 0.0

        intersect_area = (intersect_right - intersect_left) * (intersect_bottom - intersect_top)
        bbox_area = scale * scale

        if bbox_area <= 0:
            return 0.0

        return intersect_area / bbox_area

    def _caption_from_attrs(self, attrs) -> tuple[str, bool]:
        """Extract caption from HDF5 attributes."""
        which_description = attrs.get("which_llm_description", 0)
        if which_description == 2:
            caption = _as_str_attr(attrs, "llm_description2", "")
        else:
            caption = _as_str_attr(attrs, "llm_description", "")

        caption = caption.strip()
        return caption, bool(caption)

    def get_depth(self, file_path: Path) -> np.ndarray | None:
        """Get depth map for a sequence."""
        depth_file = self.get_depth_path(file_path)
        if depth_file is not None and depth_file.exists():
            return np.load(depth_file).astype(np.float32)

        return None

    def get_depth_path(self, file_path: Path) -> Path | None:
        """Return expected depth path for a sequence."""
        if self.depth_root is None:
            return None
        try:
            sequence_stem = file_path.stem
            task_name = file_path.parent.name
            part_name = file_path.parent.parent.name
            return self.depth_root / part_name / task_name / f"{sequence_stem}.npy"
        except Exception:
            return None

    def _align_depth_for_frame(
        self,
        depth_map: np.ndarray,
        joints_3d_c: np.ndarray,
        K: np.ndarray,
    ) -> dict[str, Any]:
        """Align depth to joints for a single frame."""
        from dataset.align_utils import align_depth_to_joints
        result = align_depth_to_joints(
            metric_depth=depth_map,
            joints_3d_c=joints_3d_c,
            K=K,
            H=depth_map.shape[0],
            W=depth_map.shape[1],
            min_valid_joints=5,
            outlier_threshold=0.3,
            use_robust_estimation=True,
        )
        return result

    def _scale_intrinsics_to_depth(
        self,
        K: np.ndarray,
        depth_shape: tuple[int, int],
        rgb_size: tuple[int, int] | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Scale intrinsics from RGB to depth map resolution."""
        depth_h, depth_w = int(depth_shape[0]), int(depth_shape[1])
        info: dict[str, Any] = {
            "depth_size": [depth_w, depth_h],
            "rgb_size": list(rgb_size) if rgb_size is not None else None,
            "intrinsics_scaled_to_depth": False,
            "scale_x": 1.0,
            "scale_y": 1.0,
        }

        if rgb_size is None:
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

        info.update({
            "intrinsics_scaled_to_depth": bool(depth_w != rgb_w or depth_h != rgb_h),
            "scale_x": float(scale_x),
            "scale_y": float(scale_y),
        })
        return K_depth, info

    def build_sequence(self):
        """Build all sequences and export packages."""
        counter = 0
        alignment_metrics_records = []
        for file_idx, path in enumerate(self.files):
            offset = self.first_frame_offsets.get(file_idx, 0)
            if offset < 0:
                continue
            length = self._get_sequence_length(path) - offset

            if length < self.min_motion_frames:
                continue

            if self.export_packages:
                save_path = self.export_root / f"seq_{file_idx}.h5"
                if os.path.exists(save_path):
                    continue

            clip_info, depth_alignment_info = self._build_sequence(file_idx, path, offset)
            if clip_info is not None:
                print(f"egodex: {counter}")
                counter += 1
                if depth_alignment_info:
                    alignment_metrics_records.append(
                        self._make_depth_alignment_metrics_record(clip_info, path)
                    )
                    if depth_alignment_info['success'] and self.export_packages:
                        h5_path = self.export_root / f"seq_{file_idx}.h5"
                        self._save_clip_to_hdf5(clip_info, h5_path)

        if alignment_metrics_records:
            metrics_dir = Path("align_vis") / self.depth_source / "egodex" / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = metrics_dir / "align_metrics.csv"
            self._save_alignment_metrics_csv(alignment_metrics_records, metrics_path)
            print(f"[EgoDex] saved depth alignment metrics: {metrics_path}")

    def _make_depth_alignment_metrics_record(self, clip_info: dict[str, Any], path: Path) -> dict[str, Any]:
        info = dict(clip_info.get("depth_alignment_info", {}))
        meta = clip_info.get("meta", {})
        return {
            "dataset": "egodex",
            "depth_source": self.depth_source,
            "seq_idx": int(meta.get("seq_idx", -1)),
            "sequence_id": str(meta.get("sequence_id", path.name)),
            "source_file": str(path),
            "success": bool(info.get("success", "scale" in info)),
            "error": info.get("error", ""),
            "scale": info.get("scale", np.nan),
            "num_valid_joints": info.get("num_valid_joints", np.nan),
            "mean_error_mm": info.get("mean_error_mm", np.nan),
            "median_error_mm": info.get("median_error_mm", np.nan),
            "depth_path": info.get("depth_path", ""),
            "depth_h": info.get("depth_h", np.nan),
            "depth_w": info.get("depth_w", np.nan),
            "rgb_h": info.get("rgb_h", np.nan),
            "rgb_w": info.get("rgb_w", np.nan),
            "intrinsics_scaled_to_depth": info.get("intrinsics_scaled_to_depth", False),
            "scale_x": info.get("scale_x", np.nan),
            "scale_y": info.get("scale_y", np.nan),
            "first_frame_offset": meta.get("first_frame_offset", np.nan),
            "length": meta.get("length", np.nan),
        }

    @staticmethod
    def _save_alignment_metrics_csv(rows: list[dict[str, Any]], save_path: Path) -> None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with save_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _get_sequence_length(self, path: Path) -> int:
        """Get sequence length from HDF5 file."""
        h5py = _import_h5py()
        with h5py.File(path, "r") as f:
            return int(f["transforms/camera"].shape[0])

    def _build_sequence(self, file_idx: int, path: Path, offset: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Build a single sequence clip_info."""
        h5py = _import_h5py()

        with h5py.File(path, "r") as f:
            T_w2c_raw = self._read_camera_w2c(f)
            full_length = int(T_w2c_raw.shape[0])

            if offset >= full_length:
                return None

            # Apply offset
            T_w2c_raw = T_w2c_raw[offset:]
            length = full_length - offset

            # Read hand joints (full length, then apply offset)
            joints_w_full, joint_conf_full = self._read_hand_joints(f, full_length)
            joints_w = joints_w_full[offset:]
            joint_conf = joint_conf_full[offset:]
            joints_3d_c = _transform_points(T_w2c_raw, joints_w.reshape(length, -1, 3))
            joints_3d_c = joints_3d_c.reshape_as(joints_w)

            # Get caption
            caption, has_text = self._caption_from_attrs(f.attrs)

            # Get intrinsics
            K = self._get_camera_intrinsics(f)

        # Normalize transforms
        normed_T_w2c = normalize_T_w2c(T_w2c_raw)
        gravity_vec = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32)

        # Build clip_info (similar to HOT3DCLIP structure)
        clip_info: dict[str, Any] = {
            "meta": {
                "dataset_id": "egodex",
                "seq_idx": file_idx,
                "sequence_id": str(self._relative_sequence_path(path)),
                "length": length,
                "handside": "both",
                "is_ego": True,
                "first_frame_offset": offset,
            },
            "length": length,
            # EgoDex provides joints directly, not MANO params
            "joints_3d_c": joints_3d_c,  # (F, 2, 21, 3)
            "joints_3d_w": joints_w,  # (F, 2, 21, 3)
            "joint_confidence": joint_conf,  # (F, 2, 21)
            # Dummy MANO params (zero-filled, consistent with EgoDexDataset)
            "mano_params_c": {
                "pose": torch.zeros(length, 2, 45, dtype=torch.float32),
                "shape": torch.zeros(length, 2, 10, dtype=torch.float32),
                "global_orient": torch.zeros(length, 2, 3, dtype=torch.float32),
                "transl": torch.zeros(length, 2, 3, dtype=torch.float32),
            },
            "mano_params_w": {
                "pose": torch.zeros(length, 2, 45, dtype=torch.float32),
                "shape": torch.zeros(length, 2, 10, dtype=torch.float32),
                "global_orient": torch.zeros(length, 2, 3, dtype=torch.float32),
                "transl": torch.zeros(length, 2, 3, dtype=torch.float32),
            },
            "R_c2gv": get_R_c2gv(T_w2c_raw[:, :3, :3], axis_gravity_in_w=gravity_vec),
            "gravity_vec": gravity_vec,
            "bbx_xys": torch.zeros(length, 2, 3, dtype=torch.float32),  # Will be computed if needed
            "K_fullimg": torch.from_numpy(K).float() if K is not None else torch.eye(3, dtype=torch.float32),
            "T_w2c": normed_T_w2c,
            "cam_angvel": compute_cam_angvel(normed_T_w2c[:, :3, :3]),
            "cam_tvel": compute_cam_tvel(normed_T_w2c[:, :3, 3]),
            "caption": caption,
            "has_text": has_text,
            "mask": {
                "valid": True,
                "has_text": has_text,
                "has_mano": False,
                "has_joint3d": True,
                "has_2d": False,
                "has_cam": True,
                "has_img_mask": torch.zeros(length, dtype=torch.bool),
                "hand_valid_mask": torch.ones(length, 2, dtype=torch.bool),
                "joint_valid_mask": torch.ones(length, 2, len(EGODEX_JOINT_NAMES), dtype=torch.bool),
            },
            "condition_mask": {
                "has_2d_mask": torch.zeros(length, dtype=torch.bool),
                "has_cam_mask": torch.ones(length, dtype=torch.bool),
                "has_scene_mask": torch.zeros(length, dtype=torch.bool),
            },
        }

        first_frames = self._extract_video_frames(path, offset, 1)
        if first_frames:
            clip_info["first_img"] = first_frames[0]

        # Text encoding
        if has_text and self.text_model is not None:
            text_embeds = self._encode_texts([caption])
            clip_info["text_embeds"] = text_embeds
            clip_info["text_options"] = [caption]

        # Load hamer features and attach to clip_info
        split = self.cfg.get("DATA_SPLIT", "train")
        hamer_data = self.load_hamer_features(file_idx, split)
        if hamer_data is not None:
            f_imgseq = hamer_data["f_imgseq"]
            hamer_meta = hamer_data["hamer_meta"]
            if f_imgseq.shape[0] == length:
                clip_info["f_imgseq"] = f_imgseq
                clip_info["hamer_meta"] = hamer_meta
                clip_info["mask"]["has_img_mask"] = torch.ones(length, dtype=torch.bool)
                print(f"[EgoDex] seq {file_idx}: attached hamer features shape {f_imgseq.shape}")
            else:
                print(f"[EgoDex] seq {file_idx}: hamer f_imgseq shape {f_imgseq.shape[0]} != length {length}, skipping")

        # Depth alignment
        if self.enable_depth_alignment and K is not None and self.depth_root is not None:
            depth_path = self.get_depth_path(path)
            depth_map = self.get_depth(path)
            if depth_map is not None:
                rgb_size = self._get_video_size(path)
                K_depth, depth_info = self._scale_intrinsics_to_depth(K, depth_map.shape[:2], rgb_size)

                # Align first frame
                align_result = self._align_depth_for_frame(
                    depth_map,
                    joints_3d_c[0].cpu().numpy(),
                    K_depth,
                )

                if align_result["success"]:
                    from dataset.align_utils import build_aligned_xyz_map
                    K_depth_t = torch.as_tensor(K_depth, dtype=torch.float32)
                    xyz_map = build_aligned_xyz_map(
                        align_result["aligned_depth"],
                        K_depth_t,
                        self.depth_source,
                        source_xyz_map=None,
                        scale=align_result["scale"],
                        is_minimeter=False,
                    )
                    clip_info["xyzmap"] = xyz_map
                    clip_info["K_depth"] = K_depth_t
                    depth_alignment_info= {
                        "success": True,
                        "error": "",
                        "scale": align_result["scale"],
                        "num_valid_joints": align_result["num_valid_joints"],
                        "mean_error_mm": align_result.get("mean_error_mm", np.nan),
                        "median_error_mm": align_result.get("median_error_mm", np.nan),
                        "depth_path": str(depth_path) if depth_path is not None else "",
                        **depth_info,
                    }
                else:
                    depth_alignment_info = {
                        "success": False,
                        "error": align_result.get("error", "alignment failed"),
                        "scale": align_result.get("scale", np.nan),
                        "num_valid_joints": align_result.get("num_valid_joints", np.nan),
                        "mean_error_mm": align_result.get("mean_error_mm", np.nan),
                        "median_error_mm": align_result.get("median_error_mm", np.nan),
                        "depth_path": str(depth_path) if depth_path is not None else "",
                        **depth_info,
                    }
            else:
                depth_alignment_info = {
                    "success": False,
                    "error": "depth_map is None",
                    "scale": np.nan,
                    "num_valid_joints": np.nan,
                    "mean_error_mm": np.nan,
                    "median_error_mm": np.nan,
                    "depth_path": str(depth_path) if depth_path is not None else "",
                }

        return clip_info, depth_alignment_info

    def load_hamer_features(self, seq_idx: int, split: str = "train") -> dict[str, Any] | None:
        """Load hamer features for a sequence.

        Args:
            seq_idx: Sequence index.
            split: Dataset split name (train/val/test).

        Returns:
            Dict containing f_imgseq (T, 2, 1024) and hamer_meta, or None if loading fails.
        """
        hamer_path = self.hamer_root / split / "bbx" / f"seq_{seq_idx}.pt"
        if not hamer_path.exists():
            print(f"[EgoDex] hamer features not found: {hamer_path}")
            return None

        try:
            hamer_data = torch.load(hamer_path, map_location="cpu", weights_only=False)
            f_imgseq = hamer_data.get("f_imgseq")
            hamer_meta = hamer_data.get("hamer_meta", {})

            if f_imgseq is None:
                print(f"[EgoDex] hamer features missing f_imgseq: {hamer_path}")
                return None

            return {
                "f_imgseq": f_imgseq,
                "hamer_meta": hamer_meta,
            }
        except Exception as e:
            print(f"[EgoDex] failed to load hamer features: {hamer_path}, error: {e}")
            return None

    def _read_hand_joints(self, f, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read hand joints from HDF5 file."""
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
    
    def _save_clip_to_hdf5(self, clip_info: dict[str, Any], h5_path: Path, compression: str = "gzip") -> None:
        """Save clip_info to HDF5 file with compression.

        Args:
            clip_info: Dictionary containing clip data.
            h5_path: Path to save the HDF5 file.
            compression: Compression filter ("lz4", "gzip", etc.).
        """
        h5_path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(h5_path, "w", libver="latest") as f:
            # Metadata as attributes
            f.attrs["length"] = clip_info.get("length", 0)
            f.attrs["has_text"] = False
            f.attrs["join_key"] = f"hot3dclip_{clip_info['meta']['seq_idx']}"

            # Tensors as datasets with chunking (first_img, xyzmap)
            for key in ["first_img", "xyzmap"]:
                if key in clip_info:
                    value = clip_info[key].numpy() if isinstance(clip_info[key], torch.Tensor) else clip_info[key]
                    chunks = (1, value.shape[1], value.shape[2]) if len(value.shape) == 3 else True
                    f.create_dataset(key, data=value, compression=compression, chunks=chunks)

            # f_imgseq with special chunking
            if "f_imgseq" in clip_info:
                f_imgseq = clip_info["f_imgseq"].numpy() if isinstance(clip_info["f_imgseq"], torch.Tensor) else clip_info["f_imgseq"]
                chunks = (min(10, f_imgseq.shape[0]), f_imgseq.shape[1], f_imgseq.shape[2]) if f_imgseq.shape[0] > 0 else True
                f.create_dataset("f_imgseq", data=f_imgseq, compression=compression, chunks=chunks)

            # Dict fields as groups
            for group_key in ["mano_params_c", "mano_params_w", "mask", "meta", "depth_alignment_info"]:
                if group_key in clip_info and isinstance(clip_info[group_key], dict):
                    grp = f.create_group(group_key)
                    for subkey, subvalue in clip_info[group_key].items():
                        if isinstance(subvalue, torch.Tensor):
                            grp.create_dataset(subkey, data=subvalue.numpy(), compression=compression)
                        elif isinstance(subvalue, (int, float, str, bool, np.integer, np.floating, np.bool_)):
                            grp.attrs[subkey] = subvalue

            # Other tensor fields (R_c2gv, gravity_vec, bbx_xys, K_fullimg, kp2d, cam_angvel, cam_tvel, T_w2c)
            tensor_keys = ["R_c2gv", "gravity_vec", "bbx_xys", "K_fullimg", "K_depth", "kp2d", "cam_angvel", "cam_tvel", "T_w2c"]
            for key in tensor_keys:
                if key in clip_info and isinstance(clip_info[key], torch.Tensor):
                    f.create_dataset(key, data=clip_info[key].numpy(), compression=compression)

    def export_hamer_input(self, split: str = "train", overwrite: bool = False):
        """Export HaMeR input packages (video frames + bbx from joint projection).

        Similar to construct_dict.py's build_prepared_package for HOT3DCLIP.

        Args:
            split: Dataset split name
            overwrite: Whether to overwrite existing files
        """
        from third_party.HandInfra.lib.utils.transform import persp_project

        if self.export_hamer_input_dir is None:
            print("[EgoDex] export_hamer_input_dir not set, skipping HaMeR input export")
            return

        out_dir = Path(self.export_hamer_input_dir) / "egodex" / split
        out_dir.mkdir(parents=True, exist_ok=True)

        counter = 0
        for file_idx, path in enumerate(self.files):
            offset = self.first_frame_offsets.get(file_idx, 0)
            if offset < 0:
                continue
            length = self._get_sequence_length(path) - offset

            if length < self.min_motion_frames:
                continue

            save_path = out_dir / f"seq_{file_idx}.pt"
            if save_path.exists() and not overwrite:
                print(f"  Skip existing {save_path}")
                continue

            h5py = _import_h5py()
            with h5py.File(path, "r") as f:
                T_w2c_raw = self._read_camera_w2c(f)
                full_length = int(T_w2c_raw.shape[0])

                if offset >= full_length:
                    continue

                T_w2c = T_w2c_raw[offset:]
                length = full_length - offset

                # Read joints in world coords
                joints_w_full, _ = self._read_hand_joints(f, full_length)
                joints_w = joints_w_full[offset:]
                joints_3d_c = _transform_points(T_w2c, joints_w.reshape(length, -1, 3))
                joints_3d_c = joints_3d_c.reshape_as(joints_w)

                K = self._get_camera_intrinsics(f)

            # Extract frames from video
            mp4_path = self._get_video_path(path)
            if mp4_path is None:
                print(f"  Warning: no MP4 found for: {path}")
                continue

            frames = self._extract_video_frames(path, offset, length)
            if len(frames) == 0:
                print(f"  Warning: no frames extracted from video: {path}")
                continue

            # Compute bbx from 3D joint projection for each frame
            bbx_seq = []
            image_paths = []
            mp4_path_resolved = mp4_path.resolve()

            for frame_idx in range(length):
                frame_bbx_list = []
                for side_idx in range(2):  # left=0, right=1
                    joints_2d = persp_project(
                        joints_3d_c[frame_idx, side_idx].cpu().numpy(),
                        K,
                    )
                    bbx = self._compute_bbx_from_joints_2d(joints_2d, scale_factor=1.5)
                    frame_bbx_list.append(bbx)
                bbx_seq.append(frame_bbx_list)
                image_paths.append(f"{mp4_path_resolved}#frame={frame_idx + offset:06d}")

            # Build package similar to construct_dict.build_prepared_package
            package = {
                "name": f"seq_{file_idx}",
                "cache_key": str(self._relative_sequence_path(path).with_suffix("")),
                "meta": {
                    "dataset_id": "egodex",
                    "seq_idx": file_idx,
                    "sequence_id": str(self._relative_sequence_path(path)),
                    "length": length,
                    "handside": "both",
                    "is_ego": True,
                    "first_frame_offset": offset,
                    "source": "prepared_cache",
                },
                "length": length,
                "dataset_idxs": [],
                "image_paths": image_paths,
                "bbx_xys": torch.as_tensor(bbx_seq, dtype=torch.float32),
            }

            torch.save(package, save_path)
            counter += 1
            if counter % 100 == 0:
                print(f"  Exported {counter} HaMeR input packages...")

        print(f"[EgoDex] HaMeR input export done. Total: {counter} packages -> {out_dir}")


def build_egodex_cfg(
    split: str = "train",
    data_root: str = str(DEFAULT_EGODEX_ROOT),
    depth_root: str | None = str(DEFAULT_DA3_ROOT),
    export_root: str | None = None,
    export_hamer_input_dir: str | None = None,
    hamer_root: str | None = str(DEFAULT_HAMER_ROOT),
    first_frame_min_ratio: float = 0.5,
    first_frame_max_search: int = 50,
    enable_depth_alignment: bool = False,
    enable_text_encoding: bool = False,
    text_model_name: str = "t5-small",
    min_motion_frames: int = 30,
    camera_transform: str = "c2w",
) -> dict:
    """Build EgoDex config."""
    from yacs.config import CfgNode as CN

    base = dict(
        TYPE="EGODEX",
        DATA_ROOT=data_root,
        DEPTH_ROOT=depth_root,
        EXPORT_ROOT=export_root,
        EXPORT_HAMER_INPUT_DIR=export_hamer_input_dir,
        HAMER_ROOT=hamer_root,
        FIRST_FRAME_MIN_RATIO=first_frame_min_ratio,
        FIRST_FRAME_MAX_SEARCH=first_frame_max_search,
        ENABLE_DEPTH_ALIGNMENT=enable_depth_alignment,
        ENABLE_TEXT_ENCODING=enable_text_encoding,
        TEXT_MODEL_NAME=text_model_name,
        MIN_MOTION_FRAMES=min_motion_frames,
        CAMERA_TRANSFORM=camera_transform,
    )

    transform = dict(
        TYPE="SimpleTransform3DHPose",
        AUG=False,
        CENTER_JIT=0.0,
        SCALE_JIT=0.0,
        COLOR_JIT=0.3,
        ROT_JIT=0,
        ROT_PROB=0,
    )

    data_preset = dict(
        USE_CACHE=True,
        USE_FULL_IMAGE=False,
        BBOX_EXPAND_RATIO=1.0,
        IMAGE_SIZE=(1920, 1080),
        CENTER_IDX=0,
    )

    cfg = CN(base)
    cfg.DATA_PRESET = CN(data_preset)
    cfg.TRANSFORM = CN(transform)

    cfg.DATA_MODE = "3d_hp"
    cfg.DATA_SPLIT = split
    return cfg
