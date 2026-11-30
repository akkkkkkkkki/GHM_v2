from __future__ import annotations

import hashlib
import h5py
import json
import pickle
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import nvdiffrast.torch as dr
import numpy as np
import torch
import trimesh
from manotorch.manolayer import ManoLayer
from scipy.spatial.transform import Rotation

from third_party.HandInfra.lib.utils.transform import (
    SE3_transform,
    get_annot_center,
    get_annot_scale,
    persp_project,
)

from .align_utils import (
    align_depth_to_mesh,
    build_aligned_xyz_map,
    prepare_alignment_depth,
    save_metrics_csv,
    save_metrics_json,
    visualize_alignment,
    visualize_depth_detail,
)
from .check_first_frame_hand import FirstFrameHandChecker
from .utils import compute_cam_angvel, compute_cam_tvel, get_R_c2gv, invert_se3_batch, normalize_T_w2c


SIDE_TO_INDEX = {"left": 0, "right": 1}
SIDE_TO_SHORT = {"left": "lh", "right": "rh"}
DEFAULT_DATA_ROOT = Path("/inspire/dataset/h2o/v1")
DEFAULT_MANO_ASSETS_ROOT = Path(__file__).resolve().parents[1] / "assets" / "mano_v1_2"
DEFAULT_PACKAGE_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/packages/h2o")

OBJECT_CLASSES = {
    0: "background",
    1: "book",
    2: "espresso",
    3: "lotion",
    4: "spray",
    5: "milk",
    6: "cocoa",
    7: "chips",
    8: "cappuccino",
}
OBJECT_MESH_FILES = {
    1: ("book", "book.obj"),
    2: ("espresso", "espresso.obj"),
    3: ("lotion", "lotion.obj"),
    4: ("spray", "lotion_spray.obj"),
    5: ("milk", "milk.obj"),
    6: ("cocoa", "cocoa.obj"),
    7: ("chips", "chips.obj"),
    8: ("cappuccino", "cappuccino.obj"),
}
VERB_LABELS = {
    0: "background",
    1: "grab",
    2: "place",
    3: "open",
    4: "close",
    5: "pour",
    6: "take out",
    7: "put in",
    8: "apply",
    9: "read",
    10: "spray",
    11: "squeeze",
}
ACTION_LABELS = {
    0: "background",
    1: "grab book",
    2: "grab espresso",
    3: "grab lotion",
    4: "grab spray",
    5: "grab milk",
    6: "grab cocoa",
    7: "grab chips",
    8: "grab cappuccino",
    9: "place book",
    10: "place espresso",
    11: "place lotion",
    12: "place spray",
    13: "place milk",
    14: "place cocoa",
    15: "place chips",
    16: "place cappuccino",
    17: "open lotion",
    18: "open milk",
    19: "open chips",
    20: "close lotion",
    21: "close milk",
    22: "close chips",
    23: "pour milk",
    24: "take out espresso",
    25: "take out cocoa",
    26: "take out chips",
    27: "take out cappuccino",
    28: "put in espresso",
    29: "put in cocoa",
    30: "put in cappuccino",
    31: "apply lotion",
    32: "apply spray",
    33: "read book",
    34: "read espresso",
    35: "spray spray",
    36: "squeeze lotion",
}


def _read_vector(path: str | Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float32).reshape(-1)


def _read_scalar_int(path: str | Path) -> int:
    data = _read_vector(path)
    if data.size == 0:
        return 0
    return int(round(float(data[0])))


def _make_intrinsics(values: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size < 6:
        raise ValueError(f"H2O cam_intrinsics requires 6 values, got {values.size}")
    fx, fy, cx, cy, width, height = values[:6]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K, (int(round(float(width))), int(round(float(height))))


def _transform_root_pose(
    global_orient: np.ndarray,
    transl: np.ndarray,
    T_out_from_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    R_in = Rotation.from_rotvec(np.asarray(global_orient, dtype=np.float32)).as_matrix().astype(np.float32)
    R_out = T_out_from_in[:3, :3] @ R_in
    global_orient_out = Rotation.from_matrix(R_out).as_rotvec().astype(np.float32)
    transl_out = (T_out_from_in[:3, :3] @ np.asarray(transl, dtype=np.float32) + T_out_from_in[:3, 3]).astype(np.float32)
    return global_orient_out, transl_out


class H2O:
    """H2O ego-view package builder.

    H2O does not have a project-local parent dataset class. This adapter reads
    the official raw layout directly and exports the same package surface used
    by the existing gen_hand datasets.
    """

    def __init__(self, cfg, export_packages: bool = False):
        self.cfg = cfg
        self.name = "H2O"
        self.data_mode = cfg.get("DATA_MODE", "3d_hp")
        self.data_split = cfg.get("DATA_SPLIT", "train")
        self.root = Path(cfg.get("DATA_ROOT", DEFAULT_DATA_ROOT))
        self.cam_id = str(cfg.get("CAM_ID", "cam4"))
        if self.cam_id != "cam4":
            raise ValueError("H2O adapter currently supports ego-view cam4 only.")

        self.use_cache = bool(cfg.DATA_PRESET.get("USE_CACHE", True)) if hasattr(cfg, "DATA_PRESET") else bool(cfg.get("USE_CACHE", True))
        self.rebuild_cache = bool(cfg.get("REBUILD_CACHE", False))
        self.depth_source = str(cfg.get("DEPTH_SOURCE", "h2o"))
        self.depth_scale = float(cfg.get("DEPTH_SCALE", 0.001))
        self.enable_depth_alignment = bool(cfg.get("ENABLE_DEPTH_ALIGNMENT", True))
        self.enable_alignment_vis = bool(cfg.get("ENABLE_ALIGNMENT_VIS", False))
        self.resume_export = bool(cfg.get("RESUME_EXPORT", True))

        self.pose_split_path = Path(cfg.get("POSE_SPLIT_PATH", self.root / "label_split" / f"pose_{self.data_split}.txt"))
        self.action_split_path = Path(cfg.get("ACTION_SPLIT_PATH", self.root / "label_split" / f"action_{self.data_split}.txt"))
        self.object_assets_root = Path(cfg.get("OBJECT_ASSETS_ROOT", self.root / "object"))
        self.mano_assets_root = Path(cfg.get("MANO_ASSETS_ROOT", DEFAULT_MANO_ASSETS_ROOT))
        self.min_motion_frames = int(cfg.get("MIN_MOTION_FRAMES", 60))
        self.first_frame_min_ratio = float(cfg.get("FIRST_FRAME_MIN_RATIO", 0.3))
        self.first_frame_max_search = int(cfg.get("FIRST_FRAME_MAX_SEARCH", 50))
        self.annot_info_max_frames = int(cfg.get("ANNOT_INFO_MAX_FRAMES", 8))

        self.export_packages = export_packages
        self.export_root = Path(cfg.get("EXPORT_ROOT", DEFAULT_PACKAGE_ROOT / str(self.data_split)))
        if self.export_packages:
            self.export_root.mkdir(parents=True, exist_ok=True)

        self.light_weight_init = bool(cfg.get("LIGHT_WEIGHT_INIT", True))
        self.light_weight_len = int(cfg.get("LIGHT_WEIGHT_LEN", 5))

        self.mano_layer_left = ManoLayer(
            mano_assets_root=str(self.mano_assets_root),
            side="left",
            use_pca=False,
            flat_hand_mean=True,
        )
        self.mano_layer_right = ManoLayer(
            mano_assets_root=str(self.mano_assets_root),
            side="right",
            use_pca=False,
            flat_hand_mean=True,
        )

        self.glctx = None
        self.align_failed_seqs: list[dict[str, Any]] = []
        self.sequences: list[dict[str, Any]] = []
        self._intrinsics_cache: dict[str, tuple[np.ndarray, tuple[int, int]]] = {}
        self._mano_params_cache: dict[int, dict[str, dict[str, Any]]] = {}
        self._hand_pose_cache: dict[int, dict[str, dict[str, Any]]] = {}
        self._mano_forward_cache: dict[tuple[int, str], dict[str, Any] | None] = {}
        self._object_pose_cache: dict[int, dict[str, Any]] = {}
        self._object_pose_rt_cache: dict[int, dict[str, Any]] = {}
        self._object_mesh_cache: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}
        self._action_cache: dict[str, list[dict[str, Any]]] | None = None

        self.load_dataset()
        self._build_cache()
        self._first_frame_mark()
        self._build_annot_info()

    def __len__(self):
        return len(getattr(self, "seq_info", []))

    def __getitem__(self, idx):
        return self.sequences[idx]

    def _split_signature(self, path: Path) -> dict[str, Any]:
        signature: dict[str, Any] = {"path": str(path)}
        try:
            stat = path.stat()
            signature["mtime_ns"] = stat.st_mtime_ns
            signature["size"] = stat.st_size
        except FileNotFoundError:
            signature["missing"] = True
        return signature

    def _cache_identifier(self) -> str:
        raw = json.dumps(
            {
                "class": "H2O",
                "data_split": self.data_split,
                "root": str(self.root),
                "cam_id": self.cam_id,
                "pose_split": self._split_signature(self.pose_split_path),
                "first_frame_min_ratio": self.first_frame_min_ratio,
                "first_frame_max_search": self.first_frame_max_search,
                "depth_scale": self.depth_scale,
                "cache_version": 1,
            },
            sort_keys=True,
        )
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _parse_pose_split_line(self, line: str) -> dict[str, Any]:
        rel = Path(line.strip())
        parts = rel.parts
        if len(parts) < 6:
            raise ValueError(f"Unexpected H2O pose split entry: {line}")
        subject = parts[0]
        subject_ego = subject if subject.endswith("_ego") else f"{subject}_ego"
        action_group = parts[1]
        sequence_num = parts[2]
        cam_id = parts[3]
        folder = parts[4]
        frame_name = parts[5]
        if cam_id != self.cam_id or folder != "rgb":
            raise ValueError(f"H2O adapter expects cam4/rgb split entries, got: {line}")
        frame_idx = int(Path(frame_name).stem)
        seq_rel = Path(subject_ego) / action_group / sequence_num / cam_id
        seq_dir = self.root / seq_rel
        return {
            "sequence_id": seq_rel.as_posix(),
            "sequence_no_ego": (Path(subject) / action_group / sequence_num).as_posix(),
            "sequence_base_no_cam": (Path(subject_ego) / action_group / sequence_num).as_posix(),
            "sequence_dir": str(seq_dir),
            "frame_idx": frame_idx,
            "image_path": str(seq_dir / "rgb" / f"{frame_idx:06d}.png"),
            "rgb256_path": str(seq_dir / "rgb256" / f"{frame_idx:06d}.jpg"),
            "depth_path": str(seq_dir / "depth" / f"{frame_idx:06d}.png"),
            "cam_pose_path": str(seq_dir / "cam_pose" / f"{frame_idx:06d}.txt"),
            "hand_pose_path": str(seq_dir / "hand_pose" / f"{frame_idx:06d}.txt"),
            "mano_path": str(seq_dir / "hand_pose_mano" / f"{frame_idx:06d}.txt"),
            "obj_pose_path": str(seq_dir / "obj_pose" / f"{frame_idx:06d}.txt"),
            "obj_pose_rt_path": str(seq_dir / "obj_pose_rt" / f"{frame_idx:06d}.txt"),
            "verb_label_path": str(seq_dir / "verb_label" / f"{frame_idx:06d}.txt"),
            "action_label_path": str(seq_dir / "action_label" / f"{frame_idx:06d}.txt"),
        }

    def _get_intrinsics_for_sequence(self, sequence_dir: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
        sequence_dir = str(sequence_dir)
        cached = self._intrinsics_cache.get(sequence_dir)
        if cached is not None:
            return cached
        K, raw_img_size = _make_intrinsics(_read_vector(Path(sequence_dir) / "cam_intrinsics.txt"))
        self._intrinsics_cache[sequence_dir] = (K, raw_img_size)
        return K, raw_img_size

    def load_dataset(self):
        if not self.pose_split_path.exists():
            raise FileNotFoundError(f"H2O pose split not found: {self.pose_split_path}")

        annotations: list[dict[str, Any]] = []
        for raw_line in self.pose_split_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            annot = self._parse_pose_split_line(line)
            K, raw_img_size = self._get_intrinsics_for_sequence(annot["sequence_dir"])
            annot["cam_intr"] = K
            annot["raw_img_size"] = raw_img_size
            annotations.append(annot)

        if not annotations:
            raise RuntimeError(f"No H2O annotations found from split: {self.pose_split_path}")
        self.annotations = annotations

    def _build_cache(self):
        self.cache_identifier = self._cache_identifier()
        self.sequence_cache_path = Path("common") / "cache" / self.name / f"{self.cache_identifier}_sequences.pkl"
        self.sequence_cache_path.parent.mkdir(parents=True, exist_ok=True)

        if self.use_cache and not self.rebuild_cache and self.sequence_cache_path.exists():
            with self.sequence_cache_path.open("rb") as f:
                cached = pickle.load(f)
            self.seq_info = cached["seq_info"]
            self.seq2idxs = cached["seq2idxs"]
            return

        frames_per_sequence: dict[str, list[tuple[int, int]]] = {}
        for dataset_idx, annot in enumerate(self.annotations):
            frames_per_sequence.setdefault(annot["sequence_id"], []).append((dataset_idx, annot["frame_idx"]))

        self.seq_info = []
        self.seq2idxs = {}
        adjusted_count = 0
        removed_count = 0

        for sequence_id, frame_data in sorted(frames_per_sequence.items()):
            frame_data = sorted(set(frame_data), key=lambda item: item[1])
            runs: list[list[tuple[int, int]]] = []
            current_run: list[tuple[int, int]] = []
            previous_frame: int | None = None
            for item in frame_data:
                _, frame_idx = item
                if previous_frame is None or frame_idx == previous_frame + 1:
                    current_run.append(item)
                else:
                    if current_run:
                        runs.append(current_run)
                    current_run = [item]
                previous_frame = frame_idx
            if current_run:
                runs.append(current_run)

            for run_idx, run in enumerate(runs):
                dataset_idxs = [item[0] for item in run]
                start_offset, best_ratio = self._adjust_first_frame(dataset_idxs)
                if start_offset is None:
                    removed_count += 1
                    continue
                if start_offset > 0:
                    adjusted_count += 1

                dataset_idxs = dataset_idxs[start_offset:]
                seq_idx = len(self.seq_info)
                first_annot = self.annotations[dataset_idxs[0]]
                object_class_id = self._first_non_background_object_class(dataset_idxs)
                handside = self._detect_clip_hands(dataset_idxs)
                clip_id = f"{sequence_id}_clip_{run_idx}"
                self.seq_info.append(
                    {
                        "seq_idx": seq_idx,
                        "sequence_id": sequence_id,
                        "sequence_no_ego": first_annot["sequence_no_ego"],
                        "sequence_base_no_cam": first_annot["sequence_base_no_cam"],
                        "sequence_dir": first_annot["sequence_dir"],
                        "clip_id": clip_id,
                        "handside": handside,
                        "object_class_id": int(object_class_id),
                        "object_name": OBJECT_CLASSES.get(int(object_class_id), "unknown"),
                        "length": len(dataset_idxs),
                        "first_frame_offset": int(start_offset),
                        "first_frame_idx": int(first_annot["frame_idx"]),
                        "best_first_frame_visibility": float(best_ratio),
                    }
                )
                self.seq2idxs[seq_idx] = dataset_idxs

        print(
            f"[H2O] first-frame adjustment: "
            f"adjusted={adjusted_count}, removed={removed_count}, kept={len(self.seq_info)}"
        )

        if self.use_cache:
            with self.sequence_cache_path.open("wb") as f:
                pickle.dump({"seq_info": self.seq_info, "seq2idxs": self.seq2idxs}, f)

    def _adjust_first_frame(self, dataset_idxs: list[int]) -> tuple[int | None, float]:
        search_end = min(self.first_frame_max_search, len(dataset_idxs))
        best_ratio = 0.0
        for offset in range(search_end):
            ratio = self._frame_any_visibility(dataset_idxs[offset])
            best_ratio = max(best_ratio, ratio)
            if ratio >= self.first_frame_min_ratio:
                return offset, best_ratio
        return None, best_ratio

    def _frame_any_visibility(self, dataset_idx: int) -> float:
        ratios = []
        width, height = self.get_raw_img_size(dataset_idx)
        for side in ("left", "right"):
            bbox = self._compute_hand_bbox(dataset_idx, side, scale_factor=1.0)
            if bbox is None:
                continue
            cx, cy, scale = bbox
            ratios.append(
                FirstFrameHandChecker.compute_bbox_inside_ratio(
                    cx,
                    cy,
                    scale,
                    height,
                    width,
                    method="iou",
                )
            )
        return max(ratios) if ratios else 0.0

    def _select_valid_sampled_idxs(self, idxs: list[int], max_frames: int) -> list[int]:
        if not idxs:
            return []
        picked_positions = np.linspace(0, len(idxs) - 1, min(max_frames, len(idxs)), dtype=int)
        selected = []
        for pos in picked_positions:
            selected.append(idxs[int(pos)])
        return selected

    def _parse_mano_params(self, dataset_idx: int) -> dict[str, dict[str, Any]]:
        cached = self._mano_params_cache.get(dataset_idx)
        if cached is not None:
            return cached

        path = self.annotations[dataset_idx]["mano_path"]
        data = _read_vector(path)
        if data.size < 124:
            raise ValueError(f"H2O hand_pose_mano expects 124 values in {path}, got {data.size}")

        parsed: dict[str, dict[str, Any]] = {}
        for side, offset in (("left", 0), ("right", 62)):
            valid = bool(int(round(float(data[offset]))) == 1)
            transl = data[offset + 1 : offset + 4].astype(np.float32)
            pose48 = data[offset + 4 : offset + 52].astype(np.float32)
            shape = data[offset + 52 : offset + 62].astype(np.float32)
            parsed[side] = {
                "valid": valid,
                "global_orient": pose48[:3],
                "pose": pose48[3:],
                "pose48": pose48,
                "shape": shape,
                "transl": transl,
            }

        self._mano_params_cache[dataset_idx] = parsed
        return parsed

    def _parse_hand_pose(self, dataset_idx: int) -> dict[str, dict[str, Any]]:
        cached = self._hand_pose_cache.get(dataset_idx)
        if cached is not None:
            return cached

        path = self.annotations[dataset_idx]["hand_pose_path"]
        data = _read_vector(path)
        if data.size < 128:
            raise ValueError(f"H2O hand_pose expects 128 values in {path}, got {data.size}")

        parsed = {}
        for side, offset in (("left", 0), ("right", 64)):
            valid = bool(int(round(float(data[offset]))) == 1)
            joints = data[offset + 1 : offset + 64].reshape(21, 3).astype(np.float32)
            parsed[side] = {"valid": valid, "joints_cam": joints}
        self._hand_pose_cache[dataset_idx] = parsed
        return parsed

    def _mano_forward(self, dataset_idx: int, side: str) -> dict[str, Any] | None:
        key = (dataset_idx, side)
        if key in self._mano_forward_cache:
            return self._mano_forward_cache[key]

        params = self._parse_mano_params(dataset_idx)[side]
        if not params["valid"]:
            self._mano_forward_cache[key] = None
            return None

        go_c = torch.as_tensor(params["global_orient"], dtype=torch.float32)
        pose = torch.as_tensor(params["pose"], dtype=torch.float32)
        shape = torch.as_tensor(params["shape"], dtype=torch.float32)
        transl = np.asarray(params["transl"], dtype=np.float32)
        theta = torch.cat([go_c, pose])
        mano = self.mano_layer_left if side == "left" else self.mano_layer_right
        hand_out = mano(theta[None], shape[None])

        joints_cam = hand_out.joints[0].detach().cpu().numpy() + transl
        verts_cam = hand_out.verts[0].detach().cpu().numpy() + transl
        kp2d = persp_project(joints_cam, self.get_cam_intr(dataset_idx))
        result = {
            "joints_cam": joints_cam.astype(np.float32),
            "verts_cam": verts_cam.astype(np.float32),
            "kp2d": kp2d.astype(np.float32),
            "go_c": go_c,
            "pose": pose,
            "shape": shape,
            "transl": torch.as_tensor(transl, dtype=torch.float32),
        }
        self._mano_forward_cache[key] = result
        return result

    def _compute_hand_bbox(self, dataset_idx: int, side: str, scale_factor: float = 1.5) -> tuple[float, float, float] | None:
        mano_out = self._mano_forward(dataset_idx, side)
        if mano_out is None:
            return None
        kp2d = mano_out["kp2d"]
        center = get_annot_center(kp2d)
        scale = get_annot_scale(kp2d, scale_factor=scale_factor)
        return float(center[0]), float(center[1]), float(scale)

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict[str, list[float] | None]:
        result: dict[str, list[float] | None] = {"lh": None, "rh": None}
        for side, short_side in SIDE_TO_SHORT.items():
            mano_out = self._mano_forward(dataset_idx, side)
            if mano_out is None:
                continue
            kp2d = mano_out["kp2d"]
            x_min, y_min = kp2d.min(axis=0)
            x_max, y_max = kp2d.max(axis=0)
            pad = 20.0
            result[short_side] = [
                float(x_min - pad),
                float(y_min - pad),
                float(x_max + pad),
                float(y_max + pad),
            ]
        return result

    def _collect_visibility_for_idx(self, dataset_idx: int) -> dict[str, float | None]:
        result: dict[str, float | None] = {"lh": None, "rh": None}
        width, height = self.get_raw_img_size(dataset_idx)
        for side, short_side in SIDE_TO_SHORT.items():
            bbox = self._compute_hand_bbox(dataset_idx, side, scale_factor=1.0)
            if bbox is None:
                continue
            cx, cy, scale = bbox
            result[short_side] = float(
                FirstFrameHandChecker.compute_bbox_inside_ratio(
                    cx,
                    cy,
                    scale,
                    height,
                    width,
                    method="iou",
                )
            )
        return result

    def _detect_clip_hands(self, dataset_idxs: list[int]) -> str:
        has_left = False
        has_right = False
        for dataset_idx in dataset_idxs:
            params = self._parse_mano_params(dataset_idx)
            has_left = has_left or bool(params["left"]["valid"])
            has_right = has_right or bool(params["right"]["valid"])
            if has_left and has_right:
                return "both"
        if has_left:
            return "left"
        if has_right:
            return "right"
        return "none"

    def _parse_object_pose(self, dataset_idx: int) -> dict[str, Any]:
        cached = self._object_pose_cache.get(dataset_idx)
        if cached is not None:
            return cached

        path = self.annotations[dataset_idx]["obj_pose_path"]
        data = _read_vector(path)
        if data.size < 64:
            raise ValueError(f"H2O obj_pose expects 64 values in {path}, got {data.size}")
        class_id = int(round(float(data[0])))
        points = data[1:64].reshape(21, 3).astype(np.float32)
        parsed = {"class_id": class_id, "points_cam": points}
        self._object_pose_cache[dataset_idx] = parsed
        return parsed

    def _parse_object_pose_rt(self, dataset_idx: int) -> dict[str, Any]:
        cached = self._object_pose_rt_cache.get(dataset_idx)
        if cached is not None:
            return cached

        path = self.annotations[dataset_idx]["obj_pose_rt_path"]
        data = _read_vector(path)
        if data.size < 17:
            raise ValueError(f"H2O obj_pose_rt expects 17 values in {path}, got {data.size}")
        class_id = int(round(float(data[0])))
        T_cam_from_obj = data[1:17].reshape(4, 4).astype(np.float32)
        parsed = {"class_id": class_id, "T_cam_from_obj": T_cam_from_obj}
        self._object_pose_rt_cache[dataset_idx] = parsed
        return parsed

    def _first_non_background_object_class(self, dataset_idxs: list[int]) -> int:
        for dataset_idx in dataset_idxs:
            class_id = int(self._parse_object_pose_rt(dataset_idx)["class_id"])
            if class_id > 0:
                return class_id
        return 0

    def _project_object_point(self, dataset_idx: int) -> dict[str, Any] | None:
        obj_pose = self._parse_object_pose(dataset_idx)
        obj_rt = self._parse_object_pose_rt(dataset_idx)
        class_id = int(obj_rt["class_id"] if obj_rt["class_id"] > 0 else obj_pose["class_id"])
        if class_id <= 0:
            return None

        center_cam = np.asarray(obj_pose["points_cam"][0], dtype=np.float32)
        if not np.isfinite(center_cam).all() or center_cam[2] <= 1e-6:
            T_cam_from_obj = obj_rt["T_cam_from_obj"]
            center_cam = np.asarray(T_cam_from_obj[:3, 3], dtype=np.float32)
        if not np.isfinite(center_cam).all() or center_cam[2] <= 1e-6:
            return None

        uv = persp_project(center_cam[None], self.get_cam_intr(dataset_idx)).reshape(2).astype(np.float32)
        width, height = self.get_raw_img_size(dataset_idx)
        ratio = uv / np.array([float(width), float(height)], dtype=np.float32)
        return {
            "obj_id": int(class_id),
            "obj_name": OBJECT_CLASSES.get(int(class_id), str(class_id)),
            "uv": [float(uv[0]), float(uv[1])],
            "ratio": [float(ratio[0]), float(ratio[1])],
        }

    def _first_frame_mark(self):
        self.points_cache_path = Path("common") / "cache" / self.name / f"{self.cache_identifier}_points.pkl"
        self.points_cache_path.parent.mkdir(parents=True, exist_ok=True)

        if self.use_cache and not self.rebuild_cache and self.points_cache_path.exists():
            with self.points_cache_path.open("rb") as f:
                cached = pickle.load(f)
            self.points = cached.get("points", {})
            return

        points: dict[int, dict[str, Any]] = {}
        for seq_meta in self.seq_info:
            seq_idx = seq_meta["seq_idx"]
            dataset_idxs = self.seq2idxs.get(seq_idx, [])
            if not dataset_idxs:
                points[seq_idx] = {"objects": []}
                continue
            obj = self._project_object_point(dataset_idxs[0])
            points[seq_idx] = {"objects": [] if obj is None else [obj]}

        self.points = points
        if self.use_cache:
            with self.points_cache_path.open("wb") as f:
                pickle.dump({"points": self.points}, f)

    def _load_split_actions(self) -> dict[str, list[dict[str, Any]]]:
        if self._action_cache is not None:
            return self._action_cache

        action_cache: dict[str, list[dict[str, Any]]] = {}
        if not self.action_split_path.exists():
            self._action_cache = action_cache
            return action_cache

        lines = self.action_split_path.read_text(encoding="utf-8").splitlines()
        for raw_line in lines[1:]:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            _, sequence_path, action_label, start_act, end_act, start_frame, end_frame = parts[:7]
            seq_parts = Path(sequence_path).parts
            if not seq_parts:
                continue
            subject = seq_parts[0]
            subject_ego = subject if subject.endswith("_ego") else f"{subject}_ego"
            seq_key = (Path(subject_ego) / Path(*seq_parts[1:]) / self.cam_id).as_posix()
            label_id = int(action_label)
            event = {
                "action_label": label_id,
                "action_name": ACTION_LABELS.get(label_id, str(label_id)),
                "start": int(start_act),
                "end": int(end_act),
                "sequence_start": int(start_frame),
                "sequence_end": int(end_frame),
            }
            action_cache.setdefault(seq_key, []).append(event)

        for events in action_cache.values():
            events.sort(key=lambda item: item["start"])
        self._action_cache = action_cache
        return action_cache

    def _get_clip_actions(self, sequence_id: str, begin_frame: int, end_frame: int, clip_overlap_th=0.3, event_overlap_th=0.3):
        events = self._load_split_actions().get(sequence_id, [])
        clip_len = max(end_frame - begin_frame + 1, 1)
        actions = []
        for event in events:
            overlap = max(0, min(end_frame, event["end"]) - max(begin_frame, event["start"]) + 1)
            if overlap <= 0:
                continue
            event_len = max(event["end"] - event["start"] + 1, 1)
            ratio_clip = overlap / clip_len
            ratio_event = overlap / event_len
            if ratio_clip >= clip_overlap_th or ratio_event >= event_overlap_th:
                item = dict(event)
                item.update(
                    {
                        "duration": int(overlap),
                        "count_pct": float(ratio_clip),
                        "cover_pct": float(ratio_event),
                    }
                )
                actions.append(item)
        actions.sort(key=lambda item: item["start"])
        return actions

    def _build_annot_info(self):
        annot_info_dir = Path("annot_frames_info") / str(self.data_split)
        annot_info_dir.mkdir(parents=True, exist_ok=True)
        self.annot_info_path = annot_info_dir / "h2o.json"

        if self.use_cache and not self.rebuild_cache and self.annot_info_path.exists():
            with self.annot_info_path.open("r", encoding="utf-8") as f:
                self.annot_info = json.load(f)
            return

        annot_info = {}
        for seq_meta in self.seq_info:
            seq_idx = seq_meta["seq_idx"]
            dataset_idxs = self.seq2idxs.get(seq_idx, [])
            if not dataset_idxs:
                continue
            selected_idxs = self._select_valid_sampled_idxs(dataset_idxs, self.annot_info_max_frames)
            if not selected_idxs:
                continue

            first_idx = dataset_idxs[0]
            begin_frame = self.annotations[dataset_idxs[0]]["frame_idx"]
            end_frame = self.annotations[dataset_idxs[-1]]["frame_idx"]
            actions = self._get_clip_actions(seq_meta["sequence_id"], begin_frame, end_frame)
            action_ratio_str = "，".join([f"{a['action_name']}：{a['cover_pct']:.2f}" for a in actions]) if actions else ""
            point_objects = self.points.get(seq_idx, {"objects": []}).get("objects", [])
            first_object = point_objects[0] if point_objects else None
            annot_info[str(seq_idx)] = {
                "dataset": "h2o",
                "seq_idx": int(seq_idx),
                "sequence_id": seq_meta["sequence_id"],
                "handside": seq_meta.get("handside", "both"),
                "length": int(seq_meta["length"]),
                "first_frame_idx": int(seq_meta["first_frame_idx"]),
                "first_frame_path": str(self.get_image_path(first_idx)),
                "frame_paths": [str(self.get_image_path(idx)) for idx in selected_idxs],
                "obj_name": seq_meta.get("object_name", ""),
                "obj_id": int(seq_meta.get("object_class_id", 0)),
                "ratio": None if first_object is None else first_object["ratio"],
                "points": self.points.get(seq_idx, {"objects": []}),
                "hand_bbx_list": [self._collect_hand_bbx_for_idx(idx) for idx in selected_idxs],
                "visibility_list": [self._collect_visibility_for_idx(idx) for idx in selected_idxs],
                "actions": actions,
                "action_ratio_str": action_ratio_str,
            }

        self.annot_info = annot_info
        with self.annot_info_path.open("w", encoding="utf-8") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def build_sequence(self):
        self._build_sequence()

    def _build_sequence(self):
        if self.enable_depth_alignment and self.glctx is None:
            self.glctx = dr.RasterizeCudaContext()

        self.sequences = []
        counter = 0
        gravity_vec = torch.tensor([0, -1, 0], dtype=torch.float32)

        align_root = Path("align_vis") / self.depth_source / "h2o"
        summary_dir = align_root / "summary"
        detail_dir = align_root / "detail"
        metrics_dir = align_root / "metrics"
        if self.enable_alignment_vis:
            summary_dir.mkdir(parents=True, exist_ok=True)
            detail_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        alignment_metrics_records = []

        for seq_meta in self.seq_info:
            seq_idx = int(seq_meta["seq_idx"])
            dataset_idxs = self.seq2idxs[seq_idx]
            length = len(dataset_idxs)
            if length < self.min_motion_frames:
                continue

            h5_path = self.export_root / f"seq_{seq_idx}.h5"
            if self.export_packages and self.resume_export and h5_path.exists():
                counter += 1
                continue

            F, S = length, 2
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
            has_img_mask = torch.ones(F, dtype=torch.bool)

            cam_intr_np = self.get_cam_intr(dataset_idxs[0])
            cam_intr = torch.as_tensor(cam_intr_np, dtype=torch.float32)
            first_img = torch.as_tensor(self.get_image(dataset_idxs[0]), dtype=torch.uint8)

            for i, dataset_idx in enumerate(dataset_idxs):
                annot = self.annotations[dataset_idx]
                if not Path(annot["image_path"]).exists():
                    has_img_mask[i] = False

                T_c2w_np = self.get_extr_cam_world(dataset_idx)
                T_c2w_t = torch.as_tensor(T_c2w_np, dtype=torch.float32)
                T_w2c[i] = invert_se3_batch(T_c2w_t[None])[0]

                for side, s_idx in SIDE_TO_INDEX.items():
                    mano_out = self._mano_forward(dataset_idx, side)
                    if mano_out is None:
                        continue

                    go_c_np = mano_out["go_c"].detach().cpu().numpy()
                    transl_c_np = mano_out["transl"].detach().cpu().numpy()
                    go_w_np, transl_w_np = _transform_root_pose(go_c_np, transl_c_np, T_c2w_np)

                    go_c[i, s_idx] = mano_out["go_c"]
                    pose_c[i, s_idx] = mano_out["pose"]
                    shape_c[i, s_idx] = mano_out["shape"]
                    transl_c[i, s_idx] = mano_out["transl"]
                    go_w[i, s_idx] = torch.as_tensor(go_w_np, dtype=torch.float32)
                    pose_w[i, s_idx] = mano_out["pose"]
                    shape_w[i, s_idx] = mano_out["shape"]
                    transl_w[i, s_idx] = torch.as_tensor(transl_w_np, dtype=torch.float32)

                    kp_np = mano_out["kp2d"]
                    center = get_annot_center(kp_np)
                    scale = get_annot_scale(kp_np, scale_factor=1.5)
                    bbx[i, s_idx] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)
                    kp2d[i, s_idx] = torch.as_tensor(kp_np, dtype=torch.float32)
                    hand_valid_mask[i, s_idx] = True

            raw_depth = self.get_depth(dataset_idxs[0])
            if raw_depth is None:
                print(f"[H2O] seq {seq_idx}: depth not found, skipping")
                continue
            try:
                metric_depth_first, metric_xyz_first = prepare_alignment_depth(raw_depth, self.depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({"seq_idx": seq_idx, "error": str(e)})
                print(f"[H2O] seq {seq_idx}: {e}, skipping")
                continue

            H, W = metric_depth_first.shape
            ff_cam_intr = cam_intr_np.copy()
            orig_w, orig_h = self.get_raw_img_size(dataset_idxs[0])
            if W != orig_w or H != orig_h:
                scale_x = W / float(orig_w)
                scale_y = H / float(orig_h)
                ff_cam_intr[0, 0] *= scale_x
                ff_cam_intr[1, 1] *= scale_y
                ff_cam_intr[0, 2] *= scale_x
                ff_cam_intr[1, 2] *= scale_y

            hand_verts, hand_faces = self._first_frame_hand_mesh(
                go_c=go_c[0],
                pose_c=pose_c[0],
                shape_c=shape_c[0],
                transl_c=transl_c[0],
                hand_valid=hand_valid_mask[0],
            )
            obj_verts, obj_faces = self._first_frame_object_mesh(dataset_idxs[0])

            hand_verts_use, hand_faces_use = self._filter_mesh_in_front(hand_verts, hand_faces, seq_idx, "hand")
            obj_verts_use, obj_faces_use = self._filter_mesh_in_front(obj_verts, obj_faces, seq_idx, "object")

            if self.enable_depth_alignment and hand_verts_use is None and obj_verts_use is None:
                self.align_failed_seqs.append({"seq_idx": seq_idx, "error": "no front-facing hand/object mesh"})
                print(f"[H2O] seq {seq_idx}: no front-facing hand/object mesh, skipping")
                continue

            if self.enable_depth_alignment:
                align_result = align_depth_to_mesh(
                    metric_depth=metric_depth_first,
                    hand_verts=hand_verts_use,
                    hand_faces=hand_faces_use,
                    obj_verts=obj_verts_use,
                    obj_faces=obj_faces_use,
                    K=ff_cam_intr,
                    H=H,
                    W=W,
                    glctx=self.glctx,
                )
                if not align_result["success"]:
                    self.align_failed_seqs.append({"seq_idx": seq_idx, "error": align_result["error"]})
                    print(f"[H2O] seq {seq_idx}: alignment failed - {align_result['error']}, skipping")
                    continue

                if self.enable_alignment_vis:
                    visualize_alignment(
                        metric_depth=metric_depth_first,
                        aligned_depth=align_result["aligned_depth"],
                        rendered_depth=align_result["rendered_depth"],
                        scale=align_result["scale"],
                        save_path=str(summary_dir / f"seq_{seq_idx}.png"),
                        show=False,
                    )
                    visualize_depth_detail(
                        align_result["aligned_depth"],
                        title=f"H2O seq_{seq_idx} Aligned Depth",
                        save_path=str(detail_dir / f"seq_{seq_idx}_aligned.png"),
                        show=False,
                    )

                alignment_metrics = dict(align_result.get("metrics", {}))
                alignment_metrics.update(
                    {
                        "dataset": "h2o",
                        "depth_source": self.depth_source,
                        "seq_idx": seq_idx,
                        "sequence_id": seq_meta["sequence_id"],
                        "success": bool(align_result["success"]),
                        "error": align_result["error"],
                        "scale": float(align_result["scale"]),
                    }
                )
                alignment_metrics_records.append(alignment_metrics)
                xyzmap = build_aligned_xyz_map(
                    aligned_depth=align_result["aligned_depth"],
                    cam_intr=torch.as_tensor(ff_cam_intr, dtype=torch.float32),
                    depth_source=self.depth_source,
                    source_xyz_map=metric_xyz_first,
                    scale=align_result["scale"],
                    is_minimeter=False,
                )
            else:
                xyzmap = build_aligned_xyz_map(
                    aligned_depth=metric_depth_first,
                    cam_intr=torch.as_tensor(ff_cam_intr, dtype=torch.float32),
                    depth_source=self.depth_source,
                    source_xyz_map=metric_xyz_first,
                    is_minimeter=False,
                )

            normed_T_w2c = normalize_T_w2c(T_w2c)
            clip_info = {
                "meta": {
                    "dataset_id": "h2o",
                    "seq_idx": seq_idx,
                    "sequence_id": seq_meta["sequence_id"],
                    "clip_id": seq_meta["clip_id"],
                    "length": length,
                    "handside": seq_meta.get("handside", "both"),
                    "is_ego": True,
                    "first_frame_idx": int(seq_meta.get("first_frame_idx", 0)),
                    "object_class_id": int(seq_meta.get("object_class_id", 0)),
                    "object_name": str(seq_meta.get("object_name", "")),
                    "depth_path": self.get_depth_path(dataset_idxs[0]),
                    "depth_scale": float(self.depth_scale),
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
                "R_c2gv": get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec),
                "gravity_vec": gravity_vec,
                "bbx_xys": bbx,
                "K_fullimg": cam_intr,
                "first_img": first_img,
                "xyzmap": xyzmap,
                "kp2d": kp2d,
                "cam_angvel": compute_cam_angvel(normed_T_w2c[:, :3, :3]),
                "cam_tvel": compute_cam_tvel(normed_T_w2c[:, :3, 3]),
                "T_w2c": normed_T_w2c,
                "T_w2c_raw": T_w2c,
                "mask": {
                    "valid": True,
                    "bbx_xys": True,
                    "spv_incam_only": False,
                    "has_text": False,
                    "has_img_mask": has_img_mask,
                    "hand_valid_mask": hand_valid_mask,
                },
            }

            if self.export_packages:
                self.export_root.mkdir(parents=True, exist_ok=True)
                self._save_clip_to_hdf5(clip_info, h5_path)

            print(f"h2o: {counter}")
            counter += 1
            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    print(f"[H2O] Lightweight init: collected {self.light_weight_len} sequences, stopping early")
                    break

        if alignment_metrics_records:
            save_metrics_csv(alignment_metrics_records, str(metrics_dir / "align_metrics.csv"))
            save_metrics_json(alignment_metrics_records, str(metrics_dir / "align_metrics.json"))

        if self.align_failed_seqs:
            failed_path = Path("common") / "cache" / self.name / "align_failed_h2o.json"
            failed_path.parent.mkdir(parents=True, exist_ok=True)
            with failed_path.open("w", encoding="utf-8") as f:
                json.dump(self.align_failed_seqs, f, indent=2)

    def _filter_mesh_in_front(self, verts, faces, seq_idx: int, name: str):
        if verts is None or faces is None:
            return None, None
        if verts.size == 0 or faces.size == 0:
            return None, None
        min_z = float(np.asarray(verts)[:, 2].min())
        if min_z < 0:
            print(f"[H2O] seq {seq_idx}: {name} has vertices behind camera, skipping {name} alignment")
            return None, None
        return verts, faces

    def _first_frame_hand_mesh(self, go_c, pose_c, shape_c, transl_c, hand_valid):
        all_verts = []
        all_faces = []
        offset = 0
        for side, s_idx in SIDE_TO_INDEX.items():
            if not bool(hand_valid[s_idx]):
                continue
            mano = self.mano_layer_left if side == "left" else self.mano_layer_right
            theta = torch.cat([go_c[s_idx], pose_c[s_idx]])
            hand = mano(theta[None], shape_c[s_idx][None])
            verts = hand.verts[0].detach().cpu().numpy() + transl_c[s_idx].detach().cpu().numpy()
            faces = mano.th_faces.detach().cpu().numpy().astype(np.int32)
            all_verts.append(verts.astype(np.float32))
            all_faces.append(faces + offset)
            offset += verts.shape[0]
        if not all_verts:
            return None, None
        return np.concatenate(all_verts, axis=0), np.concatenate(all_faces, axis=0)

    def _load_object_mesh(self, class_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        cached = self._object_mesh_cache.get(class_id)
        if cached is not None or class_id in self._object_mesh_cache:
            return cached

        mesh_info = OBJECT_MESH_FILES.get(int(class_id))
        if mesh_info is None:
            self._object_mesh_cache[class_id] = None
            return None
        obj_dir, obj_file = mesh_info
        mesh_path = self.object_assets_root / obj_dir / obj_file
        if not mesh_path.exists():
            self._object_mesh_cache[class_id] = None
            return None

        mesh = trimesh.load(mesh_path, process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(getattr(mesh, "faces", np.zeros((0, 3), dtype=np.int32)), dtype=np.int32)
        if verts.size == 0 or faces.size == 0:
            self._object_mesh_cache[class_id] = None
            return None
        cached_mesh = (verts, faces)
        self._object_mesh_cache[class_id] = cached_mesh
        return cached_mesh

    def _first_frame_object_mesh(self, dataset_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        obj_rt = self._parse_object_pose_rt(dataset_idx)
        class_id = int(obj_rt["class_id"])
        if class_id <= 0:
            return None, None
        mesh = self._load_object_mesh(class_id)
        if mesh is None:
            return None, None
        verts_can, faces = mesh
        verts_cam = SE3_transform(verts_can, obj_rt["T_cam_from_obj"]).astype(np.float32)
        return verts_cam, faces

    def _save_clip_to_hdf5(self, clip_info: dict[str, Any], h5_path: Path, compression: str = "gzip") -> None:
        h5_path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(h5_path, "w", libver="latest") as f:
            f.attrs["length"] = clip_info.get("length", 0)
            f.attrs["has_text"] = False
            f.attrs["join_key"] = f"h2o_{clip_info['meta']['seq_idx']}"

            for key in ["first_img", "xyzmap"]:
                if key in clip_info:
                    value = clip_info[key].numpy() if isinstance(clip_info[key], torch.Tensor) else clip_info[key]
                    chunks = (1, value.shape[1], value.shape[2]) if len(value.shape) == 3 else True
                    f.create_dataset(key, data=value, compression=compression, chunks=chunks)

            for group_key in ["mano_params_c", "mano_params_w", "mask", "meta"]:
                if group_key not in clip_info or not isinstance(clip_info[group_key], dict):
                    continue
                grp = f.create_group(group_key)
                for subkey, subvalue in clip_info[group_key].items():
                    if isinstance(subvalue, torch.Tensor):
                        grp.create_dataset(subkey, data=subvalue.numpy(), compression=compression)
                    elif isinstance(subvalue, np.ndarray):
                        grp.create_dataset(subkey, data=subvalue, compression=compression)
                    elif isinstance(subvalue, (int, float, str, bool, np.integer, np.floating, np.bool_)):
                        grp.attrs[subkey] = subvalue
                    elif subvalue is not None:
                        grp.attrs[subkey] = json.dumps(subvalue, ensure_ascii=False)

            tensor_keys = [
                "R_c2gv",
                "gravity_vec",
                "bbx_xys",
                "K_fullimg",
                "kp2d",
                "cam_angvel",
                "cam_tvel",
                "T_w2c",
                "T_w2c_raw",
            ]
            for key in tensor_keys:
                if key in clip_info and isinstance(clip_info[key], torch.Tensor):
                    f.create_dataset(key, data=clip_info[key].numpy(), compression=compression)

    def get_depth_path(self, idx: int) -> str:
        return self.annotations[idx]["depth_path"]

    def get_depth(self, idx: int):
        depth_path = Path(self.get_depth_path(idx))
        if not depth_path.exists():
            return None
        return np.asarray(imageio.imread(depth_path), dtype=np.float32) * self.depth_scale

    def get_image_path(self, idx: int) -> str:
        return self.annotations[idx]["image_path"]

    def get_image(self, idx: int) -> np.ndarray:
        img = np.asarray(imageio.imread(self.get_image_path(idx)), dtype=np.uint8)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=-1)
        if img.shape[-1] == 4:
            img = img[..., :3]
        return img

    def get_raw_img_size(self, idx: int) -> tuple[int, int]:
        return tuple(self.annotations[idx]["raw_img_size"])

    def get_cam_intr(self, idx: int) -> np.ndarray:
        return self.annotations[idx]["cam_intr"].astype(np.float32)

    def get_extr_cam_world(self, idx: int) -> np.ndarray:
        return _read_vector(self.annotations[idx]["cam_pose_path"]).reshape(4, 4).astype(np.float32)

    def get_verb_label(self, idx: int) -> int:
        return _read_scalar_int(self.annotations[idx]["verb_label_path"])

    def get_action_label(self, idx: int) -> int:
        return _read_scalar_int(self.annotations[idx]["action_label_path"])
