from __future__ import annotations

import copy
import importlib
import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from manotorch.manolayer import ManoLayer
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle


def _load_arctic_bimanual():
    """Load only HandInfra's ARCTIC module, not every optional dataset."""
    # HandInfra's datasets/__init__.py eagerly imports DexYCB and WebDataset,
    # although neither is needed here.  Some preprocessing environments omit
    # those optional dependencies, so construct the package shell and import
    # arctic_hho directly.
    from third_party.HandInfra import lib as handinfra_lib

    sys.modules.setdefault("lib", handinfra_lib)
    datasets_package_name = "lib.datasets"
    if datasets_package_name not in sys.modules:
        datasets_dir = (
            Path(__file__).resolve().parents[1]
            / "third_party"
            / "HandInfra"
            / "lib"
            / "datasets"
        )
        datasets_package = types.ModuleType(datasets_package_name)
        datasets_package.__package__ = datasets_package_name
        datasets_package.__path__ = [str(datasets_dir)]
        sys.modules[datasets_package_name] = datasets_package
        setattr(sys.modules["lib"], "datasets", datasets_package)

    try:
        import easydict  # noqa: F401
    except ModuleNotFoundError:
        easydict_module = types.ModuleType("easydict")

        class EasyDict(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            __setattr__ = dict.__setitem__
            __delattr__ = dict.__delitem__

        easydict_module.EasyDict = EasyDict
        sys.modules["easydict"] = easydict_module

    return importlib.import_module("lib.datasets.arctic_hho").ArcticBimanual


ArcticBimanual = _load_arctic_bimanual()

from .align_utils import (
    align_depth_to_mesh,
    build_aligned_xyz_map,
    prepare_alignment_depth,
    save_metrics_csv,
    save_metrics_json,
)
from .utils import compute_cam_angvel, compute_cam_tvel, get_R_c2gv, normalize_T_w2c

try:
    import nvdiffrast.torch as dr
except Exception:  # pragma: no cover - only hit on machines without nvdiffrast
    dr = None


DEFAULT_DATA_ROOT = Path("data")
DEFAULT_DEPTH_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/arctic")
DEFAULT_EXPORT_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/packages/arctic")
DEFAULT_HAMER_INPUT_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer_input")
DEFAULT_HAMER_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer/arctic")
DEFAULT_MANO_ASSETS_ROOT = Path("assets/mano_v1_2")

ARCTIC_OBJECTS = {
    "capsulemachine",
    "box",
    "ketchup",
    "laptop",
    "microwave",
    "mixer",
    "notebook",
    "espressomachine",
    "waffleiron",
    "scissors",
    "phone",
}

JOINTS_REORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _resolve_arctic_root(data_root: str | Path) -> Path:
    """Accept either a HandInfra data root or the ARCTIC directory itself."""
    root = Path(data_root)
    candidates = [
        root,
        root / "Arctic",
        root / "arctic",
        root / "data" / "arctic_data" / "data",
        root / "arctic_data" / "data",
    ]
    for candidate in candidates:
        if (candidate / "splits").is_dir() and (candidate / "meta").is_dir():
            return candidate
    return root / "Arctic"


def _ensure_float32_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _persp_project(points_c: np.ndarray, K: np.ndarray) -> np.ndarray:
    points_c = np.asarray(points_c, dtype=np.float32)
    z = np.clip(points_c[:, 2:3], 1e-6, None)
    uvw = points_c @ K.T
    return (uvw[:, :2] / z).astype(np.float32)


def _bbox_center_scale(points_2d: np.ndarray, scale_factor: float = 1.5) -> tuple[np.ndarray, float]:
    points_2d = np.asarray(points_2d, dtype=np.float32)
    x_min, y_min = points_2d.min(axis=0)
    x_max, y_max = points_2d.max(axis=0)
    center = np.array([(x_min + x_max) * 0.5, (y_min + y_max) * 0.5], dtype=np.float32)
    scale = float(max(x_max - x_min, y_max - y_min) * scale_factor)
    return center, scale


def _xyxy_from_points(points_2d: np.ndarray, pad: float = 20.0) -> list[float]:
    x_min, y_min = points_2d.min(axis=0)
    x_max, y_max = points_2d.max(axis=0)
    return [float(x_min - pad), float(y_min - pad), float(x_max + pad), float(y_max + pad)]


def _arctic_crop_points(points_2d: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    points = np.asarray(points_2d, dtype=np.float32).copy()
    cx, cy, scale = [float(v) for v in bbox]
    side = 200.0 * scale
    factor = 1000.0 / (1.5 * side)
    points[:, 0] -= cx - 0.75 * side
    points[:, 1] -= cy - 0.75 * side
    points[:, :2] *= factor
    return points


def _xyxy_to_cxcy_scale(box: list[float] | None) -> list[float]:
    if box is None:
        return [0.0, 0.0, 0.0]
    x1, y1, x2, y2 = [float(v) for v in box]
    return [(x1 + x2) * 0.5, (y1 + y2) * 0.5, max(x2 - x1, y2 - y1)]


def _transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    return (points @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def _axis_angle_to_matrix_np(axis_angle: np.ndarray) -> np.ndarray:
    aa = torch.as_tensor(axis_angle, dtype=torch.float32)
    return axis_angle_to_matrix(aa).detach().cpu().numpy().astype(np.float32)


def _matrix_to_axis_angle_np(matrix: np.ndarray) -> np.ndarray:
    mat = torch.as_tensor(matrix, dtype=torch.float32)
    return matrix_to_axis_angle(mat).detach().cpu().numpy().astype(np.float32)


class ARCTIC(ArcticBimanual):
    """Sequence-level ARCTIC package builder for gen_hand.

    The frame-level ARCTIC parsing stays in HandInfra's ``ArcticBimanual``.
    This subclass only adds gen_hand sequence grouping, DA3/HaMeR input export,
    and final package construction.
    """

    def __init__(self, cfg, export_packages: bool = False):
        requested_split = str(_cfg_get(cfg, "DATA_SPLIT", "train"))
        preserve_timeline = bool(_cfg_get(cfg, "PRESERVE_TIMELINE", True))
        source_split = str(
            _cfg_get(
                cfg,
                "SOURCE_DATA_SPLIT",
                "val" if requested_split == "test" else requested_split,
            )
        )
        if requested_split not in {"train", "val", "test"}:
            raise ValueError(
                f"Unsupported logical ARCTIC split {requested_split!r}; "
                "expected train/val/test"
            )
        if source_split not in {"train", "val"}:
            raise ValueError(
                f"Unsupported ARCTIC GT source split {source_split!r}; "
                "package export requires train or val ground truth"
            )

        # ARCTIC's official ``test`` split has no MANO ground truth. GENHAND's
        # logical test split is the official p2 val split (held-out subject s05),
        # so let HandInfra load val while retaining ``test`` in all output paths
        # and package metadata.
        parent_cfg = copy.deepcopy(cfg)
        if hasattr(parent_cfg, "defrost"):
            parent_cfg.defrost()
        try:
            parent_cfg.DATA_SPLIT = source_split
            if preserve_timeline:
                parent_cfg.FILTER_INVISIBLE_HAND = False
        except (AttributeError, TypeError):
            parent_cfg["DATA_SPLIT"] = source_split
            if preserve_timeline:
                parent_cfg["FILTER_INVISIBLE_HAND"] = False

        self.logical_data_split = requested_split
        self.source_data_split = source_split
        super().__init__(parent_cfg)
        self.preserve_timeline = preserve_timeline
        self.data_split = requested_split
        self.name = "ARCTIC"
        self.data_root = Path(_cfg_get(cfg, "DATA_ROOT", DEFAULT_DATA_ROOT))
        self.root = _resolve_arctic_root(self.data_root)
        self.adjust_first_frame = bool(
            _cfg_get(cfg, "ADJUST_FIRST_FRAME", not self.preserve_timeline)
        )
        self.first_frame_min_ratio = float(_cfg_get(cfg, "FIRST_FRAME_MIN_RATIO", 0.3))
        self.first_frame_max_search = int(_cfg_get(cfg, "FIRST_FRAME_MAX_SEARCH", 50))
        self.min_motion_frames = int(_cfg_get(cfg, "MIN_MOTION_FRAMES", 60))
        self.both_hands_absent_split_frames = int(
            _cfg_get(cfg, "BOTH_HANDS_ABSENT_SPLIT_FRAMES", 40)
        )
        self.annot_info_max_frames = int(_cfg_get(cfg, "ANNOT_INFO_MAX_FRAMES", 8))
        self.annot_info_root = Path(_cfg_get(cfg, "ANNOT_INFO_ROOT", "annot_frames_info"))
        self.rebuild_annot_info = bool(_cfg_get(cfg, "REBUILD_ANNOT_INFO", True))
        self.depth_source = _cfg_get(cfg, "DEPTH_SOURCE", "da3")
        self.depth_root = Path(_cfg_get(cfg, "DEPTH_ROOT", DEFAULT_DEPTH_ROOT))
        self.da3_json_path = Path(
            _cfg_get(
                cfg,
                "DA3_JSON_PATH",
                f"/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/ARCTIC_{self.setup}_{self.data_split}_first_frame_adjusted.json",
            )
        )
        self.hamer_root = Path(_cfg_get(cfg, "HAMER_ROOT", DEFAULT_HAMER_ROOT))
        self.export_hamer_input_dir = _cfg_get(cfg, "EXPORT_HAMER_INPUT_DIR", None)
        self.mano_assets_root = str(_cfg_get(cfg, "MANO_ASSETS_ROOT", DEFAULT_MANO_ASSETS_ROOT))
        self.use_desk_world = bool(_cfg_get(cfg, "USE_DESK_WORLD", True))
        self.use_cache = bool(_cfg_get(_cfg_get(cfg, "DATA_PRESET", {}), "USE_CACHE", True))

        self.export_packages = export_packages
        self.export_root = Path(_cfg_get(cfg, "EXPORT_ROOT", DEFAULT_EXPORT_ROOT / f"{self.setup}_{self.data_split}"))
        self.export_format = str(_cfg_get(cfg, "EXPORT_FORMAT", "pt")).lower()
        if self.export_format not in {"pt", "h5", "hdf5"}:
            raise ValueError(f"Unsupported ARCTIC EXPORT_FORMAT={self.export_format!r}; expected pt/h5/hdf5")
        self.hdf5_compression = _cfg_get(cfg, "HDF5_COMPRESSION", "none")
        if self.export_packages:
            self.export_root.mkdir(parents=True, exist_ok=True)

        self.export_num_shards = int(_cfg_get(cfg, "EXPORT_NUM_SHARDS", 1))
        self.export_shard_id = int(_cfg_get(cfg, "EXPORT_SHARD_ID", 0))
        if self.export_num_shards <= 0 or not (
            0 <= self.export_shard_id < self.export_num_shards
        ):
            raise ValueError(
                "EXPORT_SHARD_ID must satisfy 0 <= id < EXPORT_NUM_SHARDS"
            )
        self.light_weight_init = bool(
            _cfg_get(cfg, "LIGHT_WEIGHT_INIT", not self.export_packages)
        )
        self.light_weight_len = int(_cfg_get(cfg, "LIGHT_WEIGHT_LEN", 1))
        self.align_failed_seqs: list[dict[str, Any]] = []
        self.sequences: list[dict[str, Any]] = []
        self._glctx = None
        self.mano_layer_left = ManoLayer(
            flat_hand_mean=True,
            side="left",
            mano_assets_root=self.mano_assets_root,
        )
        self.mano_layer_right = ManoLayer(
            flat_hand_mean=True,
            side="right",
            mano_assets_root=self.mano_assets_root,
        )
        self._mean_pose = {
            "left": self._arctic_mano_left.th_hands_mean.squeeze(0).detach().cpu().float(),
            "right": self._arctic_mano_right.th_hands_mean.squeeze(0).detach().cpu().float(),
        }
        self._object_mesh_cache: dict[str, dict[str, np.ndarray]] = {}

        self._load_split_data()
        self._build_cache()
        self._first_frame_mark()
        self._build_annot_info()

    def __len__(self):
        if getattr(self, "sequences", None):
            return len(self.sequences)
        return len(self.seq_info)

    def __getitem__(self, idx):
        return self.sequences[idx]

    def build_sequence(self):
        self._build_sequence()

    @property
    def split_name(self) -> str:
        return f"{self.setup}_{self.data_split}"

    @property
    def source_split_name(self) -> str:
        return f"{self.setup}_{self.source_data_split}"

    def _preload(self):
        self.root = str(_resolve_arctic_root(self.data_root))
        cache_identifier_dict = {
            "data_split": self.data_split,
            "setup": self.setup,
            "filter_invisible_hand": self.filter_invisible_hand,
            "root": self.root,
        }
        import hashlib

        cache_identifier_raw = json.dumps(cache_identifier_dict, sort_keys=True)
        self.cache_identifier = hashlib.md5(cache_identifier_raw.encode("ascii")).hexdigest()
        self.cache_path = str(Path("common") / "cache" / "Arctic" / f"{self.cache_identifier}.pkl")

    def _get_glctx(self):
        if self._glctx is None:
            if dr is None:
                raise RuntimeError("nvdiffrast is not available; cannot run depth alignment")
            self._glctx = dr.RasterizeCudaContext()
        return self._glctx

    def _load_split_data(self) -> None:
        split_path = self.root / "splits" / f"{self.source_split_name}.npy"
        if not split_path.exists():
            raise FileNotFoundError(f"ARCTIC split file not found: {split_path}")
        if not hasattr(self, "data_dict") or not hasattr(self, "imgnames"):
            raw = np.load(split_path, allow_pickle=True).item()
            self.data_dict = raw["data_dict"]
            self.imgnames = list(raw["imgnames"])
        with (self.root / "meta" / "misc.json").open("r", encoding="utf-8") as f:
            self.misc = json.load(f)

        self.world2desk = np.array(
            [
                [-0.07461686, 0.01388718, -0.99711573, 0.03258233],
                [0.99566644, -0.05461818, -0.07526905, -0.1202357],
                [-0.05550581, -0.9984109, -0.00975168, 0.9104409],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        # HandInfra names this matrix world2desk, but uses it as T_native_from_desk:
        # T_cam_from_desk = T_cam_from_native @ T_native_from_desk.
        self.T_native_from_desk = self.world2desk
        self.T_desk_from_native = np.linalg.inv(self.T_native_from_desk).astype(np.float32)

    def _cache_signature(self) -> str:
        return json.dumps(
            {
                "class": self.name,
                "root": str(self.root),
                "split": self.data_split,
                "source_split": self.source_data_split,
                "setup": self.setup,
                "filter_invisible_hand": self.filter_invisible_hand,
                "preserve_timeline": self.preserve_timeline,
                "adjust_first_frame": self.adjust_first_frame,
                "both_hands_absent_split_frames": self.both_hands_absent_split_frames,
                "min_motion_frames": self.min_motion_frames,
                "segmentation_policy_version": 1,
                "first_frame_min_ratio": self.first_frame_min_ratio,
                "first_frame_max_search": self.first_frame_max_search,
                "use_desk_world": self.use_desk_world,
                "seq_index_space": "handinfra_dataset_idx",
                "image_coord_space": "arctic_crop_v2_actual_image_size",
            },
            sort_keys=True,
        )

    def _build_cache(self) -> None:
        import hashlib

        cache_id = hashlib.md5(self._cache_signature().encode("utf-8")).hexdigest()
        cache_dir = Path("common") / "cache" / self.name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.sequence_cache_path = cache_dir / f"{cache_id}_sequences.pkl"

        if self.use_cache and self.sequence_cache_path.exists():
            with self.sequence_cache_path.open("rb") as f:
                cached = pickle.load(f)
            self.seq_info = cached["seq_info"]
            self.seq2idxs = cached["seq2idxs"]
            return

        temp_mapping: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
        for dataset_idx, ori_idx in enumerate(self.sample_idxs):
            imgname = self.imgnames[ori_idx]
            try:
                sid, seq_name, view_idx, frame_id, vidx = self._parse_imgname(imgname)
            except Exception:
                continue
            if vidx < 0:
                continue
            seq_data = self.data_dict.get(f"{sid}/{seq_name}")
            if seq_data is None:
                continue
            if "pose_l" not in seq_data.get("params", {}):
                raise ValueError(
                    f"ARCTIC source split {self.source_split_name!r} does not contain MANO ground truth "
                    f"(missing params/pose_l in {sid}/{seq_name}). Use train/val for package export."
                )
            if vidx >= seq_data["params"]["pose_l"].shape[0]:
                continue
            if (
                not self.preserve_timeline
                and self.filter_invisible_hand
                and not self._is_frame_hand_valid(seq_data, vidx, view_idx)
            ):
                continue
            temp_mapping.setdefault((sid, seq_name, view_idx), []).append((dataset_idx, frame_id))

        self.seq_info = []
        self.seq2idxs = {}
        segmented_mapping = []
        for source_seq_idx, (seq_key, source_frame_data) in enumerate(
            sorted(temp_mapping.items())
        ):
            source_frame_data.sort(key=lambda x: x[1])
            segments = self._split_on_long_both_hands_absent(source_frame_data)
            for segment_idx, segment_frame_data in enumerate(segments):
                if len(segment_frame_data) < self.min_motion_frames:
                    continue
                segmented_mapping.append(
                    (seq_key, segment_frame_data, source_seq_idx, segment_idx)
                )

        for seq_idx, (
            seq_key,
            frame_data,
            source_seq_idx,
            segment_idx,
        ) in enumerate(segmented_mapping):
            frame_data.sort(key=lambda x: x[1])
            dataset_idxs = [x[0] for x in frame_data]
            frame_ids = [x[1] for x in frame_data]
            sid, seq_name, view_idx = seq_key
            action, obj_name = self.parse_sequence_name(seq_name)
            seq_meta = {
                "seq_idx": seq_idx,
                "source_seq_idx": source_seq_idx,
                "segment_idx": segment_idx,
                "source_start_frame": frame_ids[0],
                "source_end_frame": frame_ids[-1],
                "both_hands_absent_split_frames": self.both_hands_absent_split_frames,
                "sid": sid,
                "seq_name": seq_name,
                "view_idx": int(view_idx),
                "frame_ids": frame_ids,
                "frame_idxs": dataset_idxs,
                "length": len(dataset_idxs),
                "handside": "both",
                "is_ego": int(view_idx) == 0,
                "action": action,
                "object": obj_name,
            }
            self.seq_info.append(seq_meta)
            self.seq2idxs[seq_idx] = dataset_idxs

        if self.adjust_first_frame:
            self._adjust_seqs_first_frame(
                min_ratio=self.first_frame_min_ratio,
                max_search=self.first_frame_max_search,
            )

        if self.use_cache:
            with self.sequence_cache_path.open("wb") as f:
                pickle.dump({"seq_info": self.seq_info, "seq2idxs": self.seq2idxs}, f)

    def _adjust_seqs_first_frame(self, min_ratio: float, max_search: int) -> None:
        new_seq_info = []
        new_seq2idxs = {}
        new_seq_idx = 0
        adjusted_count = 0
        removed_count = 0
        for seq_meta in self.seq_info:
            old_seq_idx = seq_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[old_seq_idx]
            best_offset = None
            best_ratio = 0.0
            for offset, dataset_idx in enumerate(dataset_idxs[: max_search + 1]):
                ratio = self._frame_min_hand_inside_ratio(dataset_idx)
                if ratio > best_ratio:
                    best_ratio = ratio
                if ratio >= min_ratio:
                    best_offset = offset
                    break
            if best_offset is None:
                removed_count += 1
                continue

            if best_offset > 0:
                adjusted_count += 1
            new_idxs = dataset_idxs[best_offset:]
            new_meta = dict(seq_meta)
            new_meta["seq_idx"] = new_seq_idx
            new_meta["frame_idxs"] = new_idxs
            new_meta["frame_ids"] = [self._parse_idx(i)[3] for i in new_idxs]
            new_meta["length"] = len(new_idxs)
            new_meta["first_frame_offset"] = int(best_offset)
            new_meta["best_first_frame_visibility"] = float(best_ratio)
            new_seq_info.append(new_meta)
            new_seq2idxs[new_seq_idx] = new_idxs
            new_seq_idx += 1

        self.seq_info = new_seq_info
        self.seq2idxs = new_seq2idxs
        print(
            f"[ARCTIC] first-frame adjusted={adjusted_count}, removed={removed_count}, kept={len(self.seq_info)}"
        )

    def _frame_min_hand_inside_ratio(self, idx: int) -> float:
        raw_w, raw_h = self.get_raw_img_size(idx)
        boxes = self._collect_hand_bbx_for_idx(idx)
        ratios = []
        for key in ("lh", "rh"):
            box = boxes.get(key)
            if box is None:
                ratios.append(0.0)
                continue
            x1, y1, x2, y2 = box
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area <= 1e-6:
                ratios.append(0.0)
                continue
            ix1 = min(max(x1, 0.0), float(raw_w))
            iy1 = min(max(y1, 0.0), float(raw_h))
            ix2 = min(max(x2, 0.0), float(raw_w))
            iy2 = min(max(y2, 0.0), float(raw_h))
            inside = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ratios.append(float(inside / area))
        return min(ratios) if ratios else 0.0

    def _is_frame_hand_valid(self, seq_data: dict[str, Any], vidx: int, view_idx: int) -> bool:
        cam = seq_data["cam_coord"]
        if view_idx >= cam["is_valid"].shape[1]:
            return False
        valid = bool(cam["is_valid"][vidx, view_idx])
        left = bool(cam["left_valid"][vidx, view_idx])
        right = bool(cam["right_valid"][vidx, view_idx])
        return valid and left and right

    def _frame_hand_visibility(self, idx: int) -> torch.Tensor:
        """Return ARCTIC's per-hand visibility flags in left/right order."""
        seq_data, _, _, view_idx, _, vidx = self._seq_data_for_idx(idx)
        cam = seq_data["cam_coord"]
        if view_idx >= cam["is_valid"].shape[1]:
            return torch.zeros(2, dtype=torch.bool)
        common_valid = bool(cam["is_valid"][vidx, view_idx])
        return torch.tensor(
            [
                common_valid and bool(cam["left_valid"][vidx, view_idx]),
                common_valid and bool(cam["right_valid"][vidx, view_idx]),
            ],
            dtype=torch.bool,
        )

    def _split_on_long_both_hands_absent(
        self,
        frame_data: list[tuple[int, int]],
    ) -> list[list[tuple[int, int]]]:
        """Drop long no-hand runs and return contiguous visible-context clips."""
        threshold = self.both_hands_absent_split_frames
        if threshold <= 0:
            return [list(frame_data)]

        segments: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []
        absent_run: list[tuple[int, int]] = []
        previous_frame_id: int | None = None

        def finish_absent_run() -> None:
            nonlocal current, absent_run
            if not absent_run:
                return
            if len(absent_run) >= threshold:
                if current:
                    segments.append(current)
                current = []
            else:
                current.extend(absent_run)
            absent_run = []

        for item in frame_data:
            dataset_idx, frame_id = item
            if previous_frame_id is not None and frame_id != previous_frame_id + 1:
                finish_absent_run()
                if current:
                    segments.append(current)
                current = []
            visible = bool(self._frame_hand_visibility(dataset_idx).any())
            if visible:
                finish_absent_run()
                current.append(item)
            else:
                absent_run.append(item)
            previous_frame_id = frame_id

        finish_absent_run()
        if current:
            segments.append(current)
        return segments

    def _parse_imgname(self, imgname: str) -> tuple[str, str, int, int, int]:
        suffix = imgname.split("/images/")[-1]
        sid, seq_name, view, filename = suffix.split("/")[-4:]
        view_idx = int(view)
        frame_id = int(Path(filename).stem)
        vidx = frame_id - int(self.misc[sid]["ioi_offset"])
        return sid, seq_name, view_idx, frame_id, vidx

    def _parse_idx(self, idx: int) -> tuple[str, str, int, int, int]:
        return self._parse_imgname(self.imgnames[self.sample_idxs[idx]])

    def _seq_data_for_idx(self, idx: int) -> tuple[dict[str, Any], str, str, int, int, int]:
        ori_idx = self.sample_idxs[idx]
        sid, seq_name, view_idx, frame_id, vidx = self._parse_imgname(self.imgnames[ori_idx])
        return self.data_dict[f"{sid}/{seq_name}"], sid, seq_name, view_idx, frame_id, vidx

    def _to_image_points(self, idx: int, points_2d: np.ndarray) -> np.ndarray:
        seq_data, _, _, view_idx, _, vidx = self._seq_data_for_idx(idx)
        if int(view_idx) == 0:
            return np.asarray(points_2d, dtype=np.float32) * 0.3
        return _arctic_crop_points(points_2d, seq_data["bbox"][vidx, view_idx])

    def _hand_joints_2d_image_for_idx(self, idx: int) -> np.ndarray:
        seq_data, _, _, view_idx, _, vidx = self._seq_data_for_idx(idx)
        joints_l = self._to_image_points(idx, seq_data["2d"]["joints.left"][vidx, view_idx][JOINTS_REORDER])
        joints_r = self._to_image_points(idx, seq_data["2d"]["joints.right"][vidx, view_idx][JOINTS_REORDER])
        return np.stack([joints_l, joints_r], axis=0).astype(np.float32)

    def _cam_intr_image_for_idx(self, idx: int) -> np.ndarray:
        K = np.asarray(self.get_cam_intr(idx), dtype=np.float32).copy()
        seq_data, _, _, view_idx, _, vidx = self._seq_data_for_idx(idx)
        if int(view_idx) != 0:
            cx, cy, scale = [float(v) for v in seq_data["bbox"][vidx, view_idx]]
            side = 200.0 * scale
            factor = 1000.0 / (1.5 * side)
            crop_x0 = cx - 0.75 * side
            crop_y0 = cy - 0.75 * side
            K[0, 2] -= crop_x0
            K[1, 2] -= crop_y0
            K[0, :] *= factor
            K[1, :] *= factor
            return K
        raw_w, raw_h = self.get_raw_img_size(idx)
        img_h, img_w = self.get_image(idx).shape[:2]
        if raw_w != img_w or raw_h != img_h:
            K[0, 0] *= img_w / float(raw_w)
            K[1, 1] *= img_h / float(raw_h)
            K[0, 2] *= img_w / float(raw_w)
            K[1, 2] *= img_h / float(raw_h)
        return K

    def parse_sequence_name(self, seq_name: str) -> tuple[str, str]:
        parts = seq_name.split("_")
        obj_name = parts[0]
        action = parts[1] if len(parts) > 1 else "interact"
        return action, obj_name

    def _native_pose_shape_trans(self, idx: int, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seq_data, _, _, _, _, vidx = self._seq_data_for_idx(idx)
        suffix = "l" if side == "left" else "r"
        params = seq_data["params"]
        rot_w = _ensure_float32_array(params[f"rot_{suffix}"][vidx])
        pose_residual = _ensure_float32_array(params[f"pose_{suffix}"][vidx])
        shape = _ensure_float32_array(params[f"shape_{suffix}"][vidx])
        trans_w = _ensure_float32_array(params[f"trans_{suffix}"][vidx])
        return rot_w, pose_residual, shape, trans_w

    def _package_pose(self, pose_residual: np.ndarray, side: str) -> torch.Tensor:
        return torch.as_tensor(pose_residual, dtype=torch.float32) + self._mean_pose[side]

    def _hand_root_world(self, rot_w: np.ndarray, pose_residual: np.ndarray, shape: np.ndarray, trans_w: np.ndarray, side: str) -> torch.Tensor:
        mano = self._arctic_mano_left if side == "left" else self._arctic_mano_right
        theta = torch.as_tensor(np.concatenate([rot_w, pose_residual]), dtype=torch.float32)[None]
        beta = torch.as_tensor(shape, dtype=torch.float32)[None]
        out = mano(theta, beta)
        return out.joints[0, 0].detach().cpu() + torch.as_tensor(trans_w, dtype=torch.float32)

    def _mano_flat_root_offset(self, global_orient: torch.Tensor, pose: torch.Tensor, shape: torch.Tensor, side: str) -> torch.Tensor:
        mano = self.mano_layer_left if side == "left" else self.mano_layer_right
        theta = torch.cat([global_orient, pose], dim=0)[None]
        out = mano(theta, shape[None])
        return out.joints[0, 0].detach().cpu()

    def _native_to_package_root_rot(self, root_native: torch.Tensor, rot_native: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_desk_world:
            return root_native, rot_native
        T = torch.as_tensor(self.T_desk_from_native, dtype=torch.float32)
        root_pkg = (T[:3, :3] @ root_native) + T[:3, 3]
        rot_pkg = matrix_to_axis_angle(T[:3, :3] @ axis_angle_to_matrix(rot_native))
        return root_pkg, rot_pkg

    def _frame_hand_params(self, idx: int) -> dict[str, torch.Tensor]:
        # HandInfra's ARCTIC parent exposes MANO root orientation and joints in
        # camera space. Build camera params from that source of truth, then
        # derive desk-world params with T_c2w. This avoids mixing raw ARCTIC
        # trans_* with cam_coord, which use slightly different root definitions.
        T_w2c = torch.as_tensor(self.get_extr_cam_world(idx), dtype=torch.float32)
        T_c2w = torch.linalg.inv(T_w2c)
        R_c2w = T_c2w[:3, :3]
        mano_pose_c = torch.as_tensor(self.get_mano_pose(idx), dtype=torch.float32)
        mano_shape = torch.as_tensor(self.get_mano_shape(idx), dtype=torch.float32)
        joints_c = torch.as_tensor(self.get_joints_3d(idx), dtype=torch.float32)
        result = {}
        for side_idx, side in enumerate(["left", "right"]):
            rot_c = mano_pose_c[side_idx, :3]
            pose = mano_pose_c[side_idx, 3:]
            shape = mano_shape[side_idx]
            root_c = joints_c[side_idx, self.center_idx]
            rot_w_pkg = matrix_to_axis_angle(R_c2w @ axis_angle_to_matrix(rot_c))
            root_w = (R_c2w @ root_c) + T_c2w[:3, 3]
            transl_c = root_c - self._mano_flat_root_offset(rot_c, pose, shape, side)
            transl_w = root_w - self._mano_flat_root_offset(rot_w_pkg, pose, shape, side)
            result[f"{side_idx}_pose"] = pose
            result[f"{side_idx}_shape"] = shape
            result[f"{side_idx}_go_w"] = rot_w_pkg
            result[f"{side_idx}_go_c"] = rot_c
            result[f"{side_idx}_transl_w"] = transl_w
            result[f"{side_idx}_transl_c"] = transl_c
        return result

    def _object_mesh_template(self, obj_name: str) -> dict[str, np.ndarray]:
        if obj_name not in ARCTIC_OBJECTS:
            raise ValueError(f"Unknown ARCTIC object: {obj_name}")
        if obj_name in self._object_mesh_cache:
            return self._object_mesh_cache[obj_name]
        obj_root = self.root / "meta" / "object_vtemplates" / obj_name
        mesh = trimesh.load_mesh(obj_root / "mesh.obj", process=False)
        with (obj_root / "parts.json").open("r", encoding="utf-8") as f:
            parts = np.asarray(json.load(f), dtype=bool)
        data = {
            "verts": np.asarray(mesh.vertices, dtype=np.float32) / 1000.0,
            "faces": np.asarray(mesh.faces, dtype=np.int64),
            "parts": parts,
        }
        self._object_mesh_cache[obj_name] = data
        return data

    def _object_verts_cam(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        seq_data, _, seq_name, _, _, vidx = self._seq_data_for_idx(idx)
        _, obj_name = self.parse_sequence_name(seq_name)
        template = self._object_mesh_template(obj_name)
        verts = template["verts"].copy()
        faces = template["faces"]
        parts = template["parts"]
        params = seq_data["params"]
        angle = float(params["obj_arti"][vidx])
        R_arti = _axis_angle_to_matrix_np(np.array([0.0, 0.0, -angle], dtype=np.float32))
        verts[parts] = verts[parts] @ R_arti.T

        R_obj_w = _axis_angle_to_matrix_np(params["obj_rot"][vidx])
        trans_w = _ensure_float32_array(params["obj_trans"][vidx]) / 1000.0
        verts_w = verts @ R_obj_w.T + trans_w
        if self.use_desk_world:
            verts_w = _transform_points(self.T_desk_from_native, verts_w)
        T_w2c = self.get_extr_cam_world(idx)
        verts_c = _transform_points(T_w2c, verts_w)
        return verts_c.astype(np.float32), faces

    def _first_frame_mark(self) -> None:
        cache_dir = Path("common") / "cache" / self.name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.points_cache_path = cache_dir / (
            f"{self.split_name}_points_crop_v3_"
            f"abs{self.both_hands_absent_split_frames}_"
            f"min{self.min_motion_frames}.pkl"
        )
        if self.use_cache and self.points_cache_path.exists():
            with self.points_cache_path.open("rb") as f:
                self.points = pickle.load(f)["points"]
            return

        points = {}
        for seq_meta in self.seq_info:
            seq_idx = seq_meta["seq_idx"]
            idxs = self.seq2idxs[seq_idx]
            if not idxs:
                continue
            idx = idxs[0]
            seq_data, _, _, view_idx, _, vidx = self._seq_data_for_idx(idx)
            obj_points = self._to_image_points(idx, seq_data["2d"]["kp3d"][vidx, view_idx])
            xy = obj_points.mean(axis=0)
            image_h, image_w = self.get_image(idx).shape[:2]
            points[seq_idx] = {
                "object": torch.as_tensor(
                    xy / np.array([image_w, image_h], dtype=np.float32),
                    dtype=torch.float32,
                )
            }
        self.points = points
        if self.use_cache:
            with self.points_cache_path.open("wb") as f:
                pickle.dump({"points": self.points}, f)

    def _is_valid_image_idx(self, idx: int) -> bool:
        return Path(self.get_image_path(idx)).exists()

    def _select_valid_sampled_idxs(self, idxs: list[int], max_frames: int) -> list[int]:
        if not idxs:
            return []
        if len(idxs) <= max_frames:
            candidates = list(range(len(idxs)))
        else:
            candidates = np.linspace(0, len(idxs) - 1, max_frames, dtype=int).tolist()
        selected = []
        for pos in candidates:
            chosen = None
            for radius in range(len(idxs)):
                for cand in ([pos] if radius == 0 else [pos - radius, pos + radius]):
                    if 0 <= cand < len(idxs) and self._is_valid_image_idx(idxs[cand]):
                        chosen = cand
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                selected.append(idxs[chosen])
        return selected

    def _collect_hand_bbx_for_idx(self, idx: int) -> dict[str, list[float] | None]:
        try:
            joints_2d = self._hand_joints_2d_image_for_idx(idx)
            return {
                "lh": _xyxy_from_points(joints_2d[0], pad=20.0),
                "rh": _xyxy_from_points(joints_2d[1], pad=20.0),
            }
        except Exception:
            return {"lh": None, "rh": None}

    def _build_annot_info(self) -> None:
        annot_info_dir = self.annot_info_root / str(self.data_split)
        annot_info_dir.mkdir(parents=True, exist_ok=True)
        self.annot_info_path = annot_info_dir / f"arctic_{self.setup}.json"
        if self.annot_info_path.exists() and not self.rebuild_annot_info:
            with self.annot_info_path.open("r", encoding="utf-8") as f:
                self.annot_info = json.load(f)
            return

        annot_info = {}
        for seq_meta in self.seq_info:
            seq_id = seq_meta["seq_idx"]
            idxs = self.seq2idxs[seq_id]
            selected_idxs = self._select_valid_sampled_idxs(idxs, self.annot_info_max_frames)
            if not selected_idxs:
                continue
            point = self.points.get(seq_id, {}).get("object")
            point_ratio = point.tolist() if point is not None else None
            annot_info[str(seq_id)] = {
                "sequence_id": f"{seq_meta['sid']}/{seq_meta['seq_name']}/{seq_meta['view_idx']}",
                "setup": self.setup,
                "action": seq_meta["action"],
                "object": seq_meta["object"],
                "task_triplet": f"({seq_meta['action']}, {seq_meta['object']})",
                "points": {"object": point_ratio},
                "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                "handside": "both",
                "is_ego": bool(seq_meta["is_ego"]),
                "frame_paths": [self.get_image_path(i) for i in selected_idxs],
            }
        self.annot_info = annot_info
        with self.annot_info_path.open("w", encoding="utf-8") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def get_depth_path(self, idx: int) -> Path:
        _, sid, seq_name, view_idx, frame_id, _ = self._seq_data_for_idx(idx)
        return self.depth_root / self.split_name / sid / seq_name / str(view_idx) / f"{frame_id:05d}.npy"

    def get_depth(self, idx: int):
        candidates = [
            self.get_depth_path(idx),
        ]
        image_path = Path(self.get_image_path(idx))
        _, sid, seq_name, view_idx, frame_id, _ = self._seq_data_for_idx(idx)
        candidates.extend(
            [
                self.depth_root / sid / seq_name / str(view_idx) / f"{frame_id:05d}.npy",
                self.depth_root / sid / seq_name / str(view_idx) / f"{image_path.name}.npy",
            ]
        )
        for path in candidates:
            if path.exists():
                return np.load(path).astype(np.float32)
        print(f"[ARCTIC.get_depth] depth file not found, first candidate: {candidates[0]}")
        return None

    def _load_hamer_features(self, seq_idx: int, expected_length: int) -> dict[str, Any] | None:
        roots = [
            self.hamer_root / self.split_name / "bbx",
            self.hamer_root / self.split_name,
            self.hamer_root / "bbx",
            self.hamer_root,
        ]
        stems = [f"seq_{seq_idx}", str(seq_idx), f"{self.setup}_{seq_idx}"]
        candidates = [
            root / f"{stem}{suffix}"
            for root in roots
            for stem in stems
            for suffix in (".pt", ".h5", ".hdf5")
        ]
        for hamer_path in candidates:
            if not hamer_path.exists():
                continue
            if hamer_path.suffix.lower() in {".h5", ".hdf5"}:
                import h5py

                with h5py.File(hamer_path, "r") as hamer_file:
                    if "f_imgseq" not in hamer_file:
                        print(f"[ARCTIC] hamer file has no f_imgseq: {hamer_path}")
                        return None
                    f_imgseq = torch.from_numpy(
                        np.asarray(hamer_file["f_imgseq"], dtype=np.float32)
                    )
                    hamer_meta = {
                        str(key): self._jsonable(value)
                        for key, value in hamer_file.attrs.items()
                    }
            else:
                try:
                    hamer_data = torch.load(hamer_path, map_location="cpu", weights_only=False)
                except TypeError:
                    hamer_data = torch.load(hamer_path, map_location="cpu")
                f_imgseq = hamer_data.get("f_imgseq")
                hamer_meta = hamer_data.get("hamer_meta", {})
            if not torch.is_tensor(f_imgseq) or f_imgseq.ndim != 3:
                print(f"[ARCTIC] invalid hamer f_imgseq: {hamer_path}")
                return None
            if int(f_imgseq.shape[0]) != int(expected_length):
                print(
                    f"[ARCTIC] seq {seq_idx}: hamer length {int(f_imgseq.shape[0])} != package length {expected_length}"
                )
                return None
            return {"f_imgseq": f_imgseq.detach().cpu(), "hamer_meta": hamer_meta}
        return None

    def _build_sequence(self) -> None:
        self.sequences = []
        align_root = Path("align_vis") / self.depth_source / "arctic" / self.split_name
        summary_dir = align_root / "summary"
        detail_dir = align_root / "detail"
        metrics_dir = align_root / "metrics"
        for d in [summary_dir, detail_dir, metrics_dir]:
            d.mkdir(parents=True, exist_ok=True)
        alignment_metrics_records = []
        counter = 0

        for seq_meta in self.seq_info:
            seq_id = seq_meta["seq_idx"]
            if seq_id % self.export_num_shards != self.export_shard_id:
                continue
            dataset_idxs = self.seq2idxs[seq_id]
            length = len(dataset_idxs)
            if length < self.min_motion_frames:
                continue
            if self.export_packages:
                suffix = ".pt" if self.export_format == "pt" else ".h5"
                save_path = self.export_root / f"seq_{seq_id}{suffix}"
                if save_path.exists():
                    continue

            F, S = length, 2
            image_paths = [self.get_image_path(idx) for idx in dataset_idxs]
            pose_c = torch.zeros(F, S, 45, dtype=torch.float32)
            shape_c = torch.zeros(F, S, 10, dtype=torch.float32)
            go_c = torch.zeros(F, S, 3, dtype=torch.float32)
            transl_c = torch.zeros(F, S, 3, dtype=torch.float32)
            pose_w = torch.zeros(F, S, 45, dtype=torch.float32)
            shape_w = torch.zeros(F, S, 10, dtype=torch.float32)
            go_w = torch.zeros(F, S, 3, dtype=torch.float32)
            transl_w = torch.zeros(F, S, 3, dtype=torch.float32)
            bbx = torch.zeros(F, S, 3, dtype=torch.float32)
            kp2d = torch.zeros(F, S, 21, 2, dtype=torch.float32)
            T_w2c = torch.zeros(F, 4, 4, dtype=torch.float32)
            hand_valid_mask = torch.zeros(F, S, dtype=torch.bool)
            has_bbx_mask = torch.zeros(F, S, dtype=torch.bool)
            has_img_mask = torch.zeros(F, dtype=torch.bool)

            for i, idx in enumerate(dataset_idxs):
                frame_params = self._frame_hand_params(idx)
                joints_2d = self._hand_joints_2d_image_for_idx(idx)
                T_w2c[i] = torch.as_tensor(self.get_extr_cam_world(idx), dtype=torch.float32)
                has_img_mask[i] = Path(self.get_image_path(idx)).exists()
                frame_visibility = self._frame_hand_visibility(idx)
                for side_idx in range(2):
                    pose = frame_params[f"{side_idx}_pose"]
                    shape = frame_params[f"{side_idx}_shape"]
                    pose_c[i, side_idx] = pose
                    pose_w[i, side_idx] = pose
                    shape_c[i, side_idx] = shape
                    shape_w[i, side_idx] = shape
                    go_c[i, side_idx] = frame_params[f"{side_idx}_go_c"]
                    go_w[i, side_idx] = frame_params[f"{side_idx}_go_w"]
                    transl_c[i, side_idx] = frame_params[f"{side_idx}_transl_c"]
                    transl_w[i, side_idx] = frame_params[f"{side_idx}_transl_w"]
                    kp2d[i, side_idx] = torch.as_tensor(joints_2d[side_idx], dtype=torch.float32)
                    center, scale = _bbox_center_scale(joints_2d[side_idx], scale_factor=1.5)
                    bbx[i, side_idx] = torch.tensor([center[0], center[1], scale], dtype=torch.float32)
                    mano_values = torch.cat(
                        [
                            pose.reshape(-1),
                            shape.reshape(-1),
                            frame_params[f"{side_idx}_go_c"].reshape(-1),
                            frame_params[f"{side_idx}_go_w"].reshape(-1),
                            frame_params[f"{side_idx}_transl_c"].reshape(-1),
                            frame_params[f"{side_idx}_transl_w"].reshape(-1),
                        ]
                    )
                    hand_valid_mask[i, side_idx] = bool(torch.isfinite(mano_values).all())
                    has_bbx_mask[i, side_idx] = bool(
                        frame_visibility[side_idx]
                        and np.isfinite(center).all()
                        and np.isfinite(scale)
                        and scale > 0.0
                    )

            first_idx = dataset_idxs[0]
            first_img = torch.as_tensor(self.get_image(first_idx), dtype=torch.uint8)
            cam_intr_raw = torch.as_tensor(self.get_cam_intr(first_idx), dtype=torch.float32)
            cam_intr = torch.as_tensor(self._cam_intr_image_for_idx(first_idx), dtype=torch.float32)
            gravity_vec = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
            normed_T_w2c = normalize_T_w2c(T_w2c)
            cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])
            cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])
            R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)

            metric_depth_first = self.get_depth(first_idx)
            if metric_depth_first is None:
                print(f"[ARCTIC] seq {seq_id}: metric depth not found, skipping")
                continue
            try:
                metric_depth_first, metric_xyz_first = prepare_alignment_depth(metric_depth_first, self.depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({"seq_id": seq_id, "error": str(e)})
                print(f"[ARCTIC] seq {seq_id}: {e}, skipping")
                continue

            H, W = metric_depth_first.shape
            raw_w, raw_h = self.get_raw_img_size(first_idx)
            ff_cam_intr = cam_intr_raw.detach().cpu().numpy().copy()
            if W != raw_w or H != raw_h:
                ff_cam_intr[0, 0] *= W / float(raw_w)
                ff_cam_intr[1, 1] *= H / float(raw_h)
                ff_cam_intr[0, 2] *= W / float(raw_w)
                ff_cam_intr[1, 2] *= H / float(raw_h)
                print(f"[ARCTIC] Scaled intrinsics from [{raw_w}, {raw_h}] to [{W}, {H}]")

            all_hand_verts = []
            all_hand_faces = []
            hand_faces = [
                self._mano_faces(self.mano_layer_left),
                self._mano_faces(self.mano_layer_right),
            ]
            for side_idx, side in enumerate(["left", "right"]):
                mano = self.mano_layer_left if side == "left" else self.mano_layer_right
                theta_c = torch.cat([go_c[0, side_idx], pose_c[0, side_idx]])[None]
                hand = mano(theta_c, shape_c[0, side_idx][None])
                hand_verts = hand.verts[0].detach().cpu().numpy() + transl_c[0, side_idx].numpy()
                all_hand_verts.append(hand_verts.astype(np.float32))
                all_hand_faces.append(hand_faces[side_idx])
            merged_hand_verts = np.concatenate(all_hand_verts, axis=0)
            merged_hand_faces = np.concatenate([all_hand_faces[0], all_hand_faces[1] + len(all_hand_verts[0])], axis=0)

            try:
                obj_verts, obj_faces = self._object_verts_cam(first_idx)
            except Exception as e:
                print(f"[ARCTIC] seq {seq_id}: failed to build object mesh: {e}")
                obj_verts, obj_faces = None, None

            align_result = align_depth_to_mesh(
                metric_depth=metric_depth_first,
                hand_verts=merged_hand_verts,
                hand_faces=merged_hand_faces,
                obj_verts=obj_verts,
                obj_faces=obj_faces,
                K=ff_cam_intr,
                H=H,
                W=W,
                glctx=self._get_glctx(),
            )

            if not self.export_packages:
                from .align_utils import visualize_alignment, visualize_depth_detail

                visualize_alignment(
                    metric_depth=metric_depth_first,
                    aligned_depth=align_result["aligned_depth"],
                    rendered_depth=align_result["rendered_depth"],
                    scale=align_result["scale"],
                    save_path=str(summary_dir / f"seq_{seq_id}.png"),
                    show=False,
                )
                visualize_depth_detail(
                    align_result["aligned_depth"],
                    title=f"ARCTIC seq_{seq_id} Aligned Depth",
                    save_path=str(detail_dir / f"seq_{seq_id}_aligned.png"),
                    show=False,
                )
                alignment_metrics = dict(align_result.get("metrics", {}))
                alignment_metrics.update(
                    {
                        "dataset": "arctic",
                        "depth_source": self.depth_source,
                        "seq_idx": int(seq_id),
                        "sequence_key": f"{seq_meta['sid']}/{seq_meta['seq_name']}/{seq_meta['view_idx']}",
                        "success": bool(align_result["success"]),
                        "error": align_result["error"],
                        "scale": float(align_result["scale"]),
                    }
                )
                alignment_metrics_records.append(alignment_metrics)
                save_metrics_json(alignment_metrics, metrics_dir / f"seq_{seq_id}.json")

            if not align_result["success"]:
                self.align_failed_seqs.append(
                    {"seq_id": seq_id, "sequence": seq_meta["seq_name"], "error": align_result["error"]}
                )
                print(f"[ARCTIC] seq {seq_id}: alignment failed - {align_result['error']}, skipping")
                continue

            K_depth = torch.as_tensor(ff_cam_intr, dtype=torch.float32)
            xyzmap = build_aligned_xyz_map(
                aligned_depth=align_result["aligned_depth"],
                cam_intr=K_depth,
                depth_source=self.depth_source,
                source_xyz_map=metric_xyz_first,
                scale=align_result["scale"],
                is_minimeter=False,
            )

            mask_info = {
                "valid": True,
                "bbx_xys": True,
                "spv_incam_only": False,
                "has_text": True,
                "hand_valid_mask": hand_valid_mask,
                "has_bbx_mask": has_bbx_mask,
                "has_img_mask": has_img_mask,
            }
            clip_info = {
                "join_key": f"{self.setup}_{seq_id}",
                "meta": {
                    "dataset_id": "arctic",
                    "seq_id": seq_id,
                    "split": self.data_split,
                    "source_split": self.source_data_split,
                    "length": length,
                    "handside": "both",
                    "is_ego": bool(seq_meta["is_ego"]),
                    "setup": self.setup,
                    "subject": seq_meta["sid"],
                    "sequence_name": seq_meta["seq_name"],
                    "view_idx": int(seq_meta["view_idx"]),
                    "action": seq_meta["action"],
                    "source_seq_idx": int(seq_meta["source_seq_idx"]),
                    "segment_idx": int(seq_meta["segment_idx"]),
                    "source_start_frame": int(seq_meta["source_start_frame"]),
                    "source_end_frame": int(seq_meta["source_end_frame"]),
                    "both_hands_absent_split_frames": self.both_hands_absent_split_frames,
                    "object": seq_meta["object"],
                    "first_frame_offset": int(seq_meta.get("first_frame_offset", 0)),
                    "timeline_policy": (
                        f"split_both_hands_absent_ge_{self.both_hands_absent_split_frames}"
                    ),
                },
                "length": length,
                "mano_params_c": {
                    "pose": pose_c,
                    "shape": shape_c,
                    "global_orient": go_c,
                    "transl": transl_c,
                },
                "mano_params_w": {
                    "pose": pose_w,
                    "shape": shape_w,
                    "global_orient": go_w,
                    "transl": transl_w,
                },
                "R_c2gv": R_c2gv,
                "gravity_vec": gravity_vec,
                "bbx_xys": bbx,
                "K_fullimg": cam_intr,
                "K_depth": K_depth,
                "first_img": first_img,
                "image_paths": image_paths,
                "object_coord_ratio": torch.as_tensor(
                    self.points.get(seq_id, {}).get("object", [0.5, 0.5]),
                    dtype=torch.float32,
                ),
                "xyzmap": xyzmap,
                "kp2d": kp2d,
                "cam_angvel": cam_angvel,
                "cam_tvel": cam_tvel,
                "T_w2c": normed_T_w2c,
                "T_w2c_raw": T_w2c,
                "mask": mask_info,
            }
            hamer_data = self._load_hamer_features(seq_id, length)
            if hamer_data is not None:
                clip_info["f_imgseq"] = hamer_data["f_imgseq"]
                clip_info["hamer_meta"] = hamer_data["hamer_meta"]

            print(f"arctic: {counter}")
            counter += 1
            if self.export_packages:
                suffix = ".pt" if self.export_format == "pt" else ".h5"
                save_path = self.export_root / f"seq_{seq_id}{suffix}"
                if self.export_format == "pt":
                    torch.save(clip_info, save_path)
                else:
                    self._save_clip_to_hdf5(clip_info, save_path, compression=self.hdf5_compression)
            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    break

        if self.align_failed_seqs:
            self.export_root.mkdir(parents=True, exist_ok=True)
            failed_path = self.export_root / (
                f"align_failed_seqs_shard_{self.export_shard_id:03d}_of_"
                f"{self.export_num_shards:03d}.json"
            )
            with failed_path.open("w", encoding="utf-8") as f:
                json.dump(self.align_failed_seqs, f, indent=2)
            print(f"[ARCTIC] saved {len(self.align_failed_seqs)} failed alignments to {failed_path}")
        if not self.export_packages:
            save_metrics_csv(alignment_metrics_records, metrics_dir / "align_metrics.csv")
            save_metrics_json(alignment_metrics_records, metrics_dir / "align_metrics.json")

    @staticmethod
    def _mano_faces(mano_layer: ManoLayer) -> np.ndarray:
        if hasattr(mano_layer, "th_faces"):
            return mano_layer.th_faces.detach().cpu().numpy().astype(np.int64)
        if hasattr(mano_layer, "faces"):
            return np.asarray(mano_layer.faces, dtype=np.int64)
        return np.asarray(mano_layer.get_mano_closed_faces(), dtype=np.int64)

    def _save_clip_to_hdf5(
        self,
        clip_info: dict[str, Any],
        h5_path: Path,
        compression: str | None = "none",
    ) -> None:
        import h5py

        h5_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = h5_path.with_suffix(h5_path.suffix + ".tmp")
        with h5py.File(tmp_path, "w", libver="latest") as f:
            f.attrs["length"] = int(clip_info.get("length", 0))
            f.attrs["join_key"] = str(clip_info.get("join_key", ""))
            f.attrs["caption"] = str(clip_info.get("caption", ""))
            f.attrs["has_text"] = bool(clip_info.get("has_text", False))
            for key, value in clip_info.items():
                if key in {"length", "join_key", "caption", "has_text"}:
                    continue
                self._write_hdf5_value(f, key, value, compression=compression)
        tmp_path.replace(h5_path)

    def _write_hdf5_value(self, parent: Any, key: str, value: Any, compression: str | None) -> None:
        if torch.is_tensor(value):
            self._write_hdf5_array(parent, key, value.detach().cpu().numpy(), compression)
            return
        if isinstance(value, np.ndarray):
            self._write_hdf5_array(parent, key, value, compression)
            return
        if isinstance(value, dict):
            group = parent.create_group(key)
            for subkey, subvalue in value.items():
                self._write_hdf5_value(group, str(subkey), subvalue, compression)
            return
        if isinstance(value, (list, tuple)):
            if self._is_scalar_sequence(value):
                parent.attrs[key] = json.dumps(list(value), ensure_ascii=False)
                return
            group = parent.create_group(key)
            group.attrs["_sequence_type"] = "list"
            for idx, item in enumerate(value):
                self._write_hdf5_value(group, str(idx), item, compression)
            return
        if isinstance(value, (str, int, float, bool, np.integer, np.floating, np.bool_)):
            parent.attrs[key] = value
            return
        if value is None:
            parent.attrs[key] = ""
            return
        parent.attrs[key] = json.dumps(self._jsonable(value), ensure_ascii=False)

    def _write_hdf5_array(self, parent: Any, key: str, value: np.ndarray, compression: str | None) -> None:
        if value.shape == ():
            parent.attrs[key] = value.item()
            return
        kwargs: dict[str, Any] = {"chunks": self._hdf5_chunks(key, value.shape)}
        if compression and compression != "none":
            kwargs["compression"] = compression
        parent.create_dataset(key, data=value, **kwargs)

    @staticmethod
    def _hdf5_chunks(key: str, shape: tuple[int, ...]) -> tuple[int, ...] | bool:
        if key in ("first_img", "xyzmap") and len(shape) == 3 and shape[0] > 0:
            return (1, shape[1], shape[2])
        if key == "f_imgseq" and len(shape) == 3 and shape[0] > 0:
            return (min(10, shape[0]), shape[1], shape[2])
        return True

    @staticmethod
    def _is_scalar_sequence(value: list[Any] | tuple[Any, ...]) -> bool:
        scalar_types = (str, int, float, bool, np.integer, np.floating, np.bool_)
        return all(isinstance(item, scalar_types) or item is None for item in value)

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(k): ARCTIC._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [ARCTIC._jsonable(v) for v in value]
        return value

    def export_da3_json(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else self.da3_json_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for seq_meta in self.seq_info:
            idxs = self.seq2idxs[seq_meta["seq_idx"]]
            if not idxs:
                continue
            idx = idxs[0]
            _, sid, seq_name, view_idx, frame_id, vidx = self._seq_data_for_idx(idx)
            K_img = self._cam_intr_image_for_idx(idx)
            files.append(
                {
                    "rgb": self.get_image_path(idx),
                    "depth": str(self.get_depth_path(idx)),
                    "sequence_id": f"{self.split_name}/{sid}/{seq_name}/{view_idx}",
                    "arctic_sequence_id": f"{sid}/{seq_name}/{view_idx}",
                    "sid": sid,
                    "seq_name": seq_name,
                    "view_idx": int(view_idx),
                    "frame_idx": int(frame_id),
                    "vidx": int(vidx),
                    "is_ego": bool(view_idx == 0),
                    "first_frame_offset": int(seq_meta.get("first_frame_offset", 0)),
                    "first_frame_visibility": float(seq_meta.get("best_first_frame_visibility", 0.0)),
                    "cam_in": [float(K_img[0, 0]), float(K_img[1, 1]), float(K_img[0, 2]), float(K_img[1, 2])],
                }
            )
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"files": files}, f, indent=2)
        return out_path

    def export_hamer_input(self, overwrite: bool = False, out_dir: str | Path | None = None) -> Path:
        root = Path(out_dir) if out_dir is not None else Path(self.export_hamer_input_dir or DEFAULT_HAMER_INPUT_ROOT)
        out_path = root / "arctic" / self.split_name
        out_path.mkdir(parents=True, exist_ok=True)
        counter = 0
        manifest = []
        for seq_meta in self.seq_info:
            seq_id = seq_meta["seq_idx"]
            idxs = self.seq2idxs[seq_id]
            if len(idxs) < self.min_motion_frames:
                continue
            save_path = out_path / f"seq_{seq_id}.pt"
            if save_path.exists() and not overwrite:
                manifest.append({"seq_id": seq_id, "path": str(save_path), "status": "skipped"})
                continue
            image_paths = [str(Path(self.get_image_path(i)).resolve()) for i in idxs]
            bbx_seq = []
            for idx in idxs:
                hand_bbx = self._collect_hand_bbx_for_idx(idx)
                left_box = _xyxy_to_cxcy_scale(hand_bbx.get("lh"))
                right_box = _xyxy_to_cxcy_scale(hand_bbx.get("rh"))
                left_box[2] *= 1.5
                right_box[2] *= 1.5
                bbx_seq.append([left_box, right_box])
            package = {
                "name": f"seq_{seq_id}",
                "cache_key": f"{self.split_name}/{seq_id}",
                "meta": {
                    "dataset_id": "arctic",
                    "seq_idx": seq_id,
                    "setup": self.setup,
                    "split": self.data_split,
                    "source_split": self.source_data_split,
                    "subject": seq_meta["sid"],
                    "sequence_name": seq_meta["seq_name"],
                    "view_idx": int(seq_meta["view_idx"]),
                    "length": len(idxs),
                    "handside": "both",
                    "is_ego": bool(seq_meta["is_ego"]),
                    "source": "prepared_cache",
                },
                "length": len(idxs),
                "dataset_idxs": idxs,
                "image_paths": image_paths,
                "bbx_xys": torch.as_tensor(bbx_seq, dtype=torch.float32),
            }
            torch.save(package, save_path)
            manifest.append({"seq_id": seq_id, "path": str(save_path), "status": "saved"})
            counter += 1
            if counter % 100 == 0:
                print(f"[ARCTIC] exported {counter} HaMeR input packages")
        manifest_path = out_path / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"[ARCTIC] HaMeR input export done: {counter} saved -> {out_path}")
        return out_path

    def get_seq_length_stats(self) -> dict[str, Any]:
        lengths = [seq_info["length"] for seq_info in getattr(self, "seq_info", [])]
        if not lengths:
            return {"num_seqs": 0, "mean": 0.0, "min": 0, "max": 0, "lengths": []}
        arr = np.asarray(lengths, dtype=np.float64)
        return {
            "num_seqs": int(arr.size),
            "mean": float(arr.mean()),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "lengths": lengths,
        }
