from __future__ import annotations

import hashlib
import h5py
import json
import os
import pickle
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import nvdiffrast.torch as dr
import numpy as np
import smplx
import torch
import trimesh
from manotorch.manolayer import ManoLayer
from scipy.spatial.transform import Rotation as Rotation

from third_party.HandInfra.lib.utils.transform import (
    SE3_transform,
    aa_to_rotmat,
    get_annot_center,
    get_annot_scale,
    persp_project,
    rotmat_to_aa,
)

from .align_utils import align_depth_to_mesh, build_aligned_xyz_map, prepare_alignment_depth, visualize_alignment, visualize_depth_detail, save_metrics_json, save_metrics_csv
from .utils import compute_cam_angvel, compute_cam_tvel, get_c_rootparam, get_R_c2gv, normalize_T_w2c


SIDE_TO_INDEX = {"left": 0, "right": 1}
DEFAULT_MANO_ASSETS_ROOT = Path("/inspire/hdd/project/robot-body/yanglixin-p-yanglixin/qiuyang/gen_hand/assets/mano_v1_2")
DEFAULT_PROCESSED_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/hot3d_processed")
DEFAULT_DA3_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/hot3d")
DEFAULT_PACKAGE_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/packages/hot3d")
DEFAULT_DA3_JSON = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/HOT3DCLIP_first_frame_adjusted.json")

def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _quat_wxyz_to_matrix(q_wxyz: list[float]) -> np.ndarray:
    q_xyzw = [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]
    return Rotation.from_quat(q_xyzw).as_matrix().astype(np.float32)


def _se3_from_quat_translation(transform: dict[str, Any]) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = _quat_wxyz_to_matrix(transform["quaternion_wxyz"])
    T[:3, 3] = np.asarray(transform["translation_xyz"], dtype=np.float32)
    return T


class HOT3DCLIP:
    """HOT3D-style clip package builder for gen_hand.

    This adapter expects pinhole-preprocessed frames produced by
    `script/preprocess_hot3d_pinhole.py`. Initialization builds a lightweight
    sequence cache and optionally adjusts the first frame. `build_sequence()`
    is the only stage that reads DA3 depth and exports training packages.
    """

    def __init__(self, cfg, export_packages: bool = False):
        self.cfg = cfg
        self.name = "HOT3DCLIP"
        self.data_mode = cfg.get("DATA_MODE", "3d_hp")
        self.data_root = cfg.get("DATA_ROOT", str(DEFAULT_PROCESSED_ROOT))
        self.data_split = cfg.get("DATA_SPLIT", "train")
        self.use_cache = bool(cfg.DATA_PRESET.get("USE_CACHE", True)) if hasattr(cfg, "DATA_PRESET") else True
        self.use_annotation_cache = bool(cfg.get("USE_ANNOTATION_CACHE", self.use_cache))
        self.rebuild_annotation_cache = bool(cfg.get("REBUILD_ANNOTATION_CACHE", False))
        self.root = Path(cfg.get("PROCESSED_ROOT", cfg.get("DATA_ROOT", DEFAULT_PROCESSED_ROOT)))
        split_list_path = cfg.get("SPLIT_LIST_PATH", None)
        split_list_root = cfg.get("SPLIT_LIST_ROOT", None)
        if split_list_path is None and split_list_root is not None:
            split_list_path = Path(split_list_root) / f"{self.data_split}.txt"
        self.split_list_path = Path(split_list_path) if split_list_path else None
        self._using_split_list = False
        self.depth_source = cfg.get("DEPTH_SOURCE", "da3")
        if self.depth_source != "da3":
            raise ValueError("HOT3DClip currently expects DEPTH_SOURCE='da3'.")

        self.depth_root = Path(cfg.get("DEPTH_ROOT", DEFAULT_DA3_ROOT))
        self.da3_json_path = Path(cfg.get("DA3_JSON_PATH", DEFAULT_DA3_JSON))
        self.export_packages = export_packages
        self.export_root = Path(cfg.get("EXPORT_ROOT", DEFAULT_PACKAGE_ROOT / str(self.data_split)))
        if self.export_packages:
            self.export_root.mkdir(parents=True, exist_ok=True)

        self.hamer_root = Path(cfg.get("HAMER_ROOT", "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer/hot3dclip/train/bbx"))

        self.mano_assets_root = Path(cfg.get("MANO_ASSETS_ROOT", DEFAULT_MANO_ASSETS_ROOT))
        object_assets_root = cfg.get("OBJECT_ASSETS_ROOT", None)
        self.object_assets_root = Path(object_assets_root) if object_assets_root else None
        self.min_motion_frames = int(cfg.get("MIN_MOTION_FRAMES", 60))
        self.first_frame_max_search = int(cfg.get("FIRST_FRAME_MAX_SEARCH", 50))
        self.annot_info_max_frames = int(cfg.get("ANNOT_INFO_MAX_FRAMES", 8))
        self.point_assignment = str(cfg.get("POINT_ASSIGNMENT", "single_per_hand")).lower()
        if self.point_assignment not in {"single_per_hand", "nearest_all_objects"}:
            raise ValueError("POINT_ASSIGNMENT must be 'single_per_hand' or 'nearest_all_objects'.")
        self.light_weight_init = True
        self.light_weight_len = 5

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
        self._smplx_mano = self._build_smplx_mano_layers()
        self._full_pose_cache: dict[tuple[int, str], np.ndarray] = {}
        self._sequence_shape_cache: dict[str, np.ndarray] = {}
        self.sequence_mano_shapes: dict[str, np.ndarray] = {}
        self.sequence_source_clips: dict[str, str] = {}
        self._object_mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        self.glctx = None
        self.align_failed_seqs = []
        self.sequences = []

        self.load_dataset()
        self._build_cache()
        self._first_frame_mark()
        # self._build_annot_info() 这个超级超级慢

    def _build_smplx_mano_layers(self) -> dict[str, Any]:
        model_dir = self.mano_assets_root / "models"
        return {
            "left": smplx.create(
                str(model_dir / "MANO_LEFT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=False,
                num_pca_comps=15,
            ),
            "right": smplx.create(
                str(model_dir / "MANO_RIGHT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=True,
                num_pca_comps=15,
            ),
        }

    def __len__(self):
        return len(getattr(self, "seq_info", []))

    def __getitem__(self, idx):
        return self.sequences[idx]

    def load_hamer_features(self, seq_idx: int) -> dict[str, Any] | None:
        """Load hamer features for a sequence.

        Args:
            seq_idx: Sequence index.

        Returns:
            Dict containing f_imgseq (T, 2, 1024) and hamer_meta, or None if loading fails.
        """
        hamer_path = self.hamer_root / f"{seq_idx}.pt"
        if not hamer_path.exists():
            print(f"[HOT3DClip] hamer features not found: {hamer_path}")
            return None

        try:
            hamer_data = torch.load(hamer_path, map_location="cpu", weights_only=False)
            f_imgseq = hamer_data.get("f_imgseq")
            hamer_meta = hamer_data.get("hamer_meta", {})

            if f_imgseq is None:
                print(f"[HOT3DClip] hamer features missing f_imgseq: {hamer_path}")
                return None

            return {
                "f_imgseq": f_imgseq,
                "hamer_meta": hamer_meta,
            }
        except Exception as e:
            print(f"[HOT3DClip] failed to load hamer features: {hamer_path}, error: {e}")
            return None

    def _get_manifest_paths(self, search_root: Path) -> list[Path]:
        manifest_paths = sorted(search_root.glob("*/frame_manifest.json"))
        if search_root.name == "frame_manifest.json":
            manifest_paths = [search_root]
        if (search_root / "frame_manifest.json").exists():
            manifest_paths = [search_root / "frame_manifest.json"]
        return manifest_paths

    def _get_manifest_paths_from_split_list(self, split_list_path: Path) -> list[Path]:
        if not split_list_path.exists():
            raise FileNotFoundError(f"HOT3DClip split list not found: {split_list_path}")

        manifest_paths = []
        for line in split_list_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            path = Path(item)
            if path.is_absolute() and not path.exists():
                path = self.root / path.name
            elif not path.is_absolute():
                path = self.root / path
            manifest_path = path if path.name == "frame_manifest.json" else path / "frame_manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(f"HOT3DClip manifest from split list not found: {manifest_path}")
            manifest_paths.append(manifest_path)
        return sorted(manifest_paths)

    def _resolve_processed_path(self, path_value: str | Path | None) -> Path:
        path = Path(str(path_value or ""))
        if path.exists():
            return path
        parts = path.parts
        if "hot3d_processed" in parts:
            idx = parts.index("hot3d_processed")
            rel_parts = parts[idx + 1 :]
            if rel_parts:
                candidate = self.root.joinpath(*rel_parts)
                if candidate.exists():
                    return candidate
        if path.is_absolute() and path.name:
            candidate = self.root / path.name
            if candidate.exists():
                return candidate
        return path

    def _split_list_signature(self) -> dict[str, Any]:
        if self.split_list_path is None:
            return {"mode": "directory"}

        signature: dict[str, Any] = {"mode": "list", "path": str(self.split_list_path)}
        try:
            stat = self.split_list_path.stat()
            signature["mtime_ns"] = stat.st_mtime_ns
            signature["size"] = stat.st_size
        except FileNotFoundError:
            signature["missing"] = True
        return signature

    def _build_annotation_cache_path(self, manifest_paths: list[Path]) -> Path:
        manifest_entries = []
        for path in manifest_paths:
            try:
                stat = path.stat()
                manifest_entries.append(
                    {
                        "path": str(path.resolve()),
                        "mtime_ns": stat.st_mtime_ns,
                        "size": stat.st_size,
                    }
                )
            except FileNotFoundError:
                manifest_entries.append({"path": str(path), "missing": True})

        cache_identifier_dict = {
            "class": "HOT3DClip",
            "cache_type": "annotations",
            "cache_version": 2,
            "data_split": self.data_split,
            "root": str(self.root),
            "split_list": self._split_list_signature(),
            "manifests": manifest_entries,
            "hand_shape_source": "__hand_shapes.json__",
        }
        cache_identifier_raw = json.dumps(cache_identifier_dict, sort_keys=True)
        cache_identifier = hashlib.md5(cache_identifier_raw.encode("utf-8")).hexdigest()
        cache_path = Path("common") / "cache" / self.name / f"{cache_identifier}_annotations.pkl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return cache_path

    def _load_annotation_cache(self, cache_path: Path) -> bool:
        if not self.use_annotation_cache or self.rebuild_annotation_cache or not cache_path.exists():
            return False

        with cache_path.open("rb") as f:
            cached = pickle.load(f)

        self.annotations = cached["annotations"]
        self.sequence_mano_shapes = cached["sequence_mano_shapes"]
        self.sequence_source_clips = cached["sequence_source_clips"]
        print(f"[HOT3DClip] loaded annotation cache: {cache_path}")
        return True

    def _save_annotation_cache(self, cache_path: Path) -> None:
        if not self.use_annotation_cache:
            return

        with cache_path.open("wb") as f:
            pickle.dump(
                {
                    "annotations": self.annotations,
                    "sequence_mano_shapes": self.sequence_mano_shapes,
                    "sequence_source_clips": self.sequence_source_clips,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[HOT3DClip] wrote annotation cache: {cache_path}")

    def load_dataset(self):
        if not self.root.exists():
            raise FileNotFoundError(f"HOT3DClip processed root not found: {self.root}")

        if self.split_list_path is not None:
            search_root = self.root
            manifest_paths = self._get_manifest_paths_from_split_list(self.split_list_path)
            self._using_split_list = True
            print(f"[HOT3DClip] split list={self.data_split}: {len(manifest_paths)} manifests from {self.split_list_path}")
        else:
            search_root = self.root / str(self.data_split)
            if not search_root.is_dir():
                search_root = self.root
            manifest_paths = self._get_manifest_paths(search_root)
            self._using_split_list = False

        annotation_cache_path = self._build_annotation_cache_path(manifest_paths)
        if self._load_annotation_cache(annotation_cache_path):
            if not self.annotations:
                raise RuntimeError(f"No HOT3DClip annotations found under {search_root}")
            return

        self.annotations = []
        self.sequence_mano_shapes = {}
        self.sequence_source_clips = {}
        for manifest_path in manifest_paths:
            manifest = _load_json(manifest_path)
            seq_id = str(manifest["sequence_id"])
            hot3d_sequence_id = str(manifest.get("hot3d_sequence_id", seq_id))
            source_clip = str(manifest.get("source_clip") or manifest_path.parent)
            self.sequence_source_clips[seq_id] = source_clip
            self.sequence_mano_shapes[seq_id] = self._get_sequence_mano_shape(source_clip)
            for frame in manifest.get("frames", []):
                hands_path = self._resolve_processed_path(frame["hands_json"])
                if not hands_path.exists():
                    continue
                hands = _load_json(hands_path)

                # Use the linear pinhole K generated by preprocessing for the undistorted image.
                cameras_json_path = self._resolve_processed_path(frame.get("cameras_json", ""))
                if cameras_json_path.exists():
                    cameras = _load_json(cameras_json_path)
                    camera_id = manifest.get("camera_id", "214-1")
                    cam_entry = cameras.get(camera_id, cameras.get(str(camera_id)))
                    if not cam_entry or "T_world_from_camera" not in cam_entry:
                        raise ValueError(
                            f"Camera {camera_id} not found in {cameras_json_path} "
                            f"or missing T_world_from_camera field."
                        )
                    T_world_from_camera_raw = cam_entry["T_world_from_camera"]
                elif "T_world_from_camera" in frame:
                    T_world_from_camera_raw = frame["T_world_from_camera"]
                else:
                    raise FileNotFoundError(
                        f"cameras.json not found at {cameras_json_path}, and frame has no T_world_from_camera."
                    )

                K = np.asarray(frame["K_linear"], dtype=np.float32)

                T_world_from_camera = _se3_from_quat_translation(T_world_from_camera_raw)
                image_path = self._resolve_processed_path(frame["undistort_image"])
                raw_image_path = self._resolve_processed_path(frame["raw_image"])
                annot = {
                    "sequence_id": seq_id,
                    "hot3d_sequence_id": hot3d_sequence_id,
                    "sequence_dir": str(manifest_path.parent),
                    "manifest_path": str(manifest_path),
                    "frame_idx": int(frame["frame_idx"]),
                    "timestamp_ns": int(frame["timestamp_ns"]),
                    "image_path": str(image_path),
                    "raw_image_path": str(raw_image_path),
                    "hands_path": str(hands_path),
                    "objects_path": str(frame.get("objects_json", "")),
                    "cam_intr": K,
                    "cam_extr": np.linalg.inv(T_world_from_camera).astype(np.float32),
                    "raw_img_size": (
                        int(frame.get("image_width", int(K[0, 2] * 2))),
                        int(frame.get("image_height", int(K[1, 2] * 2))),
                    ),
                    "rotation_applied": frame.get("rotation_applied", "cw90"),
                    "hands": hands,
                    "has_left_hand": "left" in hands,
                    "has_right_hand": "right" in hands,
                }
                self.annotations.append(annot)

        if not self.annotations:
            raise RuntimeError(f"No HOT3DClip annotations found under {search_root}")
        self._save_annotation_cache(annotation_cache_path)

    def _build_cache(self):
        cache_identifier_dict = {
            "class": "HOT3DClip",
            "data_split": self.data_split,
            "root": str(self.root),
            "first_frame_max_search": self.first_frame_max_search,
            "point_assignment": self.point_assignment,
            "split_list": self._split_list_signature(),
            "hand_shape_source": "__hand_shapes.json__",
        }
        cache_identifier_raw = json.dumps(cache_identifier_dict, sort_keys=True)
        cache_identifier = hashlib.md5(cache_identifier_raw.encode("ascii")).hexdigest()
        self.cache_identifier = cache_identifier
        self.sequence_cache_path = Path("common") / "cache" / self.name / f"{cache_identifier}_sequences.pkl"
        self.sequence_cache_path.parent.mkdir(parents=True, exist_ok=True)

        if self.use_cache and self.sequence_cache_path.exists():
            with self.sequence_cache_path.open("rb") as f:
                cached_data = pickle.load(f)
            self.seq_info = cached_data["seq_info"]
            self.seq2idxs = cached_data["seq2idxs"]
            return

        temp_mapping: dict[str, list[tuple[int, int]]] = {}
        for dataset_idx, annot in enumerate(self.annotations):
            temp_mapping.setdefault(annot["sequence_id"], []).append((dataset_idx, annot["frame_idx"]))

        self.seq_info = []
        self.seq2idxs = {}
        adjusted_count = 0
        removed_count = 0

        for sequence_id, frame_data in sorted(temp_mapping.items()):
            frame_data.sort(key=lambda x: x[1])
            dataset_idxs = [x[0] for x in frame_data]

            start_offset, best_visibility = self._adjust_first_frame(dataset_idxs)
            if start_offset is None:
                removed_count += 1
                continue
            if start_offset > 0:
                adjusted_count += 1

            dataset_idxs = dataset_idxs[start_offset:]
            seq_idx = len(self.seq_info)
            first_annot = self.annotations[dataset_idxs[0]]
            self.seq_info.append(
                {
                    "seq_idx": seq_idx,
                    "sequence_id": sequence_id,
                    "frame_idxs": dataset_idxs,
                    "length": len(dataset_idxs),
                    "sequence_dir": first_annot["sequence_dir"],
                    "source_clip": self.sequence_source_clips.get(sequence_id, ""),
                    "mano_shape": self.sequence_mano_shapes.get(sequence_id, np.zeros(10, dtype=np.float32)).tolist(),
                    "first_frame_offset": start_offset,
                    "first_frame_idx": first_annot["frame_idx"],
                    "first_timestamp_ns": first_annot["timestamp_ns"],
                    "best_first_frame_visibility": best_visibility,
                }
            )
            self.seq2idxs[seq_idx] = dataset_idxs

        print(
            f"[HOT3DClip] first-frame adjustment: "
            f"adjusted={adjusted_count}, removed={removed_count}, kept={len(self.seq_info)}"
        )

        if self.use_cache:
            with self.sequence_cache_path.open("wb") as f:
                pickle.dump({"seq_info": self.seq_info, "seq2idxs": self.seq2idxs}, f)

    def _frame_any_visibility(self, idx: int) -> float:
        """Get the maximum visibility score among all hands in a frame."""
        annot = self.annotations[idx]
        hands = annot["hands"]
        scores = []
        for side in ("left", "right"):
            hand = hands.get(side)
            if not isinstance(hand, dict):
                continue
            visibility = hand.get("visibilities_modeled", {}).get("214-1")
            if visibility is not None:
                scores.append(float(visibility))
        return max(scores) if scores else 0.0

    def _adjust_first_frame(self, dataset_idxs: list[int]) -> tuple[int | None, float]:
        """Find the first frame with any hand visible.

        Args:
            dataset_idxs: List of dataset indices for the sequence frames.

        Returns:
            Tuple of (offset, best_visibility). offset is None if no valid frame found.
        """
        search_end = min(self.first_frame_max_search, len(dataset_idxs))
        best_visibility = 0.0
        for offset in range(search_end):
            visibility = self._frame_any_visibility(dataset_idxs[offset])
            best_visibility = max(best_visibility, visibility)
            if visibility > 0.0:
                return offset, best_visibility
        return None, best_visibility

    def export_da3_json(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else self.da3_json_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for seq_meta in self.seq_info:
            dataset_idxs = self.seq2idxs[seq_meta["seq_idx"]]
            if not dataset_idxs:
                continue
            annot = self.annotations[dataset_idxs[0]]
            K = annot["cam_intr"]
            files.append(
                {
                    "rgb": annot["image_path"],
                    "sequence_id": annot["sequence_id"],
                    "timestamp_ns": annot["timestamp_ns"],
                    "frame_idx": annot["frame_idx"],
                    "first_frame_offset": seq_meta.get("first_frame_offset", 0),
                    "first_frame_visibility": seq_meta.get("best_first_frame_visibility", 0.0),
                    "cam_in": [
                        float(K[0, 0]),
                        float(K[1, 1]),
                        float(K[0, 2]),
                        float(K[1, 2]),
                    ],
                }
            )
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"files": files}, f, indent=2)
        return out_path

    def _is_valid_image_idx(self, dataset_idx: int) -> bool:
        return Path(self.get_image_path(dataset_idx)).exists()

    def _select_valid_sampled_idxs(self, idxs: list[int], max_frames: int) -> list[int]:
        if not idxs:
            return []

        picked_positions = np.linspace(0, len(idxs) - 1, min(max_frames, len(idxs)), dtype=int)
        validity_cache: dict[int, bool] = {}
        selected_idxs = []

        def is_valid_pos(pos: int) -> bool:
            if pos not in validity_cache:
                validity_cache[pos] = self._is_valid_image_idx(idxs[pos])
            return validity_cache[pos]

        for pos in picked_positions:
            chosen_pos = None
            for radius in range(len(idxs)):
                candidate_positions = [pos] if radius == 0 else [pos - radius, pos + radius]
                for cand_pos in candidate_positions:
                    if 0 <= cand_pos < len(idxs) and is_valid_pos(cand_pos):
                        chosen_pos = cand_pos
                        break
                if chosen_pos is not None:
                    break
            if chosen_pos is not None:
                selected_idxs.append(idxs[chosen_pos])

        return selected_idxs

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict[str, list[float] | None]:
        result: dict[str, list[float] | None] = {"lh": None, "rh": None}
        for side, key in (("left", "lh"), ("right", "rh")):
            try:
                mano_out = self._forward_mano(dataset_idx, side)
                if mano_out is None:
                    continue
                kp2d = mano_out["kp2d"]
                x_min, y_min = kp2d.min(axis=0)
                x_max, y_max = kp2d.max(axis=0)
                pad = 20.0
                result[key] = [
                    float(x_min - pad),
                    float(y_min - pad),
                    float(x_max + pad),
                    float(y_max + pad),
                ]
            except Exception:
                result[key] = None
        return result

    def _collect_visibility_for_idx(self, dataset_idx: int) -> dict[str, float | None]:
        hands = self.annotations[dataset_idx]["hands"]
        result = {"lh": None, "rh": None}
        for side, key in (("left", "lh"), ("right", "rh")):
            hand = hands.get(side)
            if isinstance(hand, dict):
                visibility = hand.get("visibilities_modeled", {}).get("214-1")
                if visibility is not None:
                    result[key] = float(visibility)
        return result

    def _iter_objects_first_entry(self, dataset_idx: int) -> list[tuple[str, dict[str, Any]]]:
        objects_path = Path(self.annotations[dataset_idx].get("objects_path", ""))
        if not objects_path.exists():
            return []
        try:
            objects_raw = _load_json(objects_path)
        except Exception:
            return []
        if not isinstance(objects_raw, dict):
            return []

        items: list[tuple[str, dict[str, Any]]] = []
        for obj_id, records in objects_raw.items():
            if not isinstance(records, list) or not records:
                continue
            first = records[0]
            if isinstance(first, dict):
                items.append((str(obj_id), first))
        return items

    def _project_object_points_for_idx(self, dataset_idx: int) -> list[dict[str, Any]]:
        annot = self.annotations[dataset_idx]
        cam_extr = annot["cam_extr"].astype(np.float32)
        cam_intr = self.get_cam_intr(dataset_idx)
        width, height = self.get_raw_img_size(dataset_idx)
        img_wh = np.array([float(width), float(height)], dtype=np.float32)
        projected: list[dict[str, Any]] = []

        for obj_id, obj_entry in self._iter_objects_first_entry(dataset_idx):
            transform = obj_entry.get("T_world_from_object")
            if not isinstance(transform, dict):
                continue
            translation = transform.get("translation_xyz")
            if not isinstance(translation, list) or len(translation) != 3:
                continue

            visibility = obj_entry.get("visibilities_modeled", {}).get("214-1")
            if visibility is not None and float(visibility) <= 0.0:
                continue

            center_world = np.asarray(translation, dtype=np.float32)
            center_cam = SE3_transform(center_world[np.newaxis, :], cam_extr).squeeze(0).astype(np.float32)
            if center_cam[2] <= 1e-6:
                continue
            uv = persp_project(center_cam[np.newaxis, :], cam_intr).reshape(2).astype(np.float32)
            ratio = (uv / img_wh).astype(np.float32)
            projected.append(
                {
                    "obj_id": obj_id,
                    "obj_name": str(obj_entry.get("object_name", obj_id)),
                    "uv": uv,
                    "ratio": ratio,
                    "visibility": None if visibility is None else float(visibility),
                }
            )

        return projected

    def _collect_points_for_first_idx(self, dataset_idx: int) -> dict[str, list[dict[str, Any]]]:
        hand_bbx = self._collect_hand_bbx_for_idx(dataset_idx)
        hand_centers: dict[str, np.ndarray] = {}
        for hand_side in ("lh", "rh"):
            bbx = hand_bbx.get(hand_side)
            if not isinstance(bbx, list) or len(bbx) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbx]
            hand_centers[hand_side] = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)

        points: dict[str, list[dict[str, Any]]] = {"lh": [], "rh": []}
        objects = self._project_object_points_for_idx(dataset_idx)
        if not objects or not hand_centers:
            return points

        for obj in objects:
            uv = obj["uv"]
            nearest_side = min(hand_centers.keys(), key=lambda side: float(np.linalg.norm(uv - hand_centers[side])))
            points[nearest_side].append(
                {
                    "obj_id": obj["obj_id"],
                    "obj_name": obj["obj_name"],
                    "ratio": [float(obj["ratio"][0]), float(obj["ratio"][1])],
                    "uv": [float(obj["uv"][0]), float(obj["uv"][1])],
                    "visibility": obj["visibility"],
                }
            )

        return points

    def _first_frame_mark(self):
        self.points_cache_idtf = f"{self.cache_identifier}_points"
        self.points_cache_path = Path("common") / "cache" / self.name / f"{self.points_cache_idtf}.pkl"
        self.points_cache_path.parent.mkdir(parents=True, exist_ok=True)

        if self.use_cache and self.points_cache_path.exists():
            with self.points_cache_path.open("rb") as f:
                cached = pickle.load(f)
            self.points = cached.get("points", {})
            return

        points: dict[int, dict[str, list[dict[str, Any]]]] = {}
        for seq_meta in self.seq_info:
            seq_idx = seq_meta["seq_idx"]
            dataset_idxs = self.seq2idxs.get(seq_idx, [])
            if not dataset_idxs:
                points[seq_idx] = {"lh": [], "rh": []}
                continue
            first_idx = dataset_idxs[0]
            points[seq_idx] = self._collect_points_for_first_idx(first_idx)

        self.points = points
        if self.use_cache:
            with self.points_cache_path.open("wb") as f:
                pickle.dump({"points": self.points}, f)

    def _build_annot_info(self):
        annot_info_dir = Path("annot_frames_info") / str(self.data_split)
        annot_info_dir.mkdir(parents=True, exist_ok=True)
        self.annot_info_path = annot_info_dir / "hot3dclip.json"

        if self.use_cache and not self._using_split_list and self.annot_info_path.exists():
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
            first_annot = self.annotations[first_idx]
            annot_info[str(seq_idx)] = {
                "dataset": "hot3dclip",
                "seq_idx": seq_idx,
                "sequence_id": seq_meta["sequence_id"],
                "hot3d_sequence_id": first_annot.get("hot3d_sequence_id"),
                "handside": "both",
                "length": seq_meta["length"],
                "first_timestamp_ns": seq_meta.get("first_timestamp_ns"),
                "first_frame_path": str(self.get_image_path(first_idx)),
                "frame_paths": [str(self.get_image_path(idx)) for idx in selected_idxs],
                "hand_bbx_list": [self._collect_hand_bbx_for_idx(idx) for idx in selected_idxs],
                "visibility_list": [self._collect_visibility_for_idx(idx) for idx in selected_idxs],
                "points": self.points.get(seq_idx, {"lh": [], "rh": []}),
            }

        self.annot_info = annot_info
        with self.annot_info_path.open("w", encoding="utf-8") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def build_sequence(self):
        self._build_sequence()

    def _build_sequence(self):
        if self.glctx is None:
            self.glctx = dr.RasterizeCudaContext()

        self.sequences = []
        counter = 0
        gravity_vec = torch.tensor([0, -1, 0], dtype=torch.float32)

        # Alignment visualization dirs
        align_root = os.path.join("align_vis", self.depth_source, "hot3dclip")
        summary_dir = os.path.join(align_root, "summary")
        detail_dir = os.path.join(align_root, "detail")
        metrics_dir = os.path.join(align_root, "metrics")
        os.makedirs(summary_dir, exist_ok=True)
        os.makedirs(detail_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)
        alignment_metrics_records = []

        for seq_meta in self.seq_info:
            seq_idx = seq_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[seq_idx]
            length = len(dataset_idxs)
            if length < self.min_motion_frames:
                continue

            if self.export_packages:
                save_path = self.export_root / f"seq_{seq_idx}.h5"
                if os.path.exists(save_path):
                    continue

            F, S = length, 2
            seq_shape = torch.as_tensor(seq_meta.get("mano_shape", np.zeros(10, dtype=np.float32)), dtype=torch.float32)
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

            for i, idx in enumerate(dataset_idxs):
                annot = self.annotations[idx]
                T_w2c_orig = torch.as_tensor(annot["cam_extr"], dtype=torch.float32)

                if not Path(annot["image_path"]).exists():
                    has_img_mask[i] = False

                rotation_applied = annot.get("rotation_applied", "cw90")
                rotate_ccw90 = rotation_applied == "cw90"
                T_w2c_i = self._rotate_T_w2c_ccw90(T_w2c_orig) if rotate_ccw90 else T_w2c_orig
                T_w2c[i] = T_w2c_i

                for side, s_idx in SIDE_TO_INDEX.items():
                    hand = annot["hands"].get(side)
                    if not isinstance(hand, dict):
                        continue
                    if hand.get("boxes_amodal", {}).get("214-1") is None:
                        continue

                    pose45 = torch.as_tensor(self._get_full_pose45(idx, side), dtype=torch.float32)
                    shape = seq_shape

                    wrist_xform = hand.get("mano_pose", {}).get("wrist_xform")
                    if not (isinstance(wrist_xform, list) and len(wrist_xform) >= 6):
                        continue

                    go_world_np = np.array(wrist_xform[:3], dtype=np.float32)
                    transl_world_np = np.array(wrist_xform[3:6], dtype=np.float32)
                    go_world_t = torch.as_tensor(go_world_np, dtype=torch.float32)
                    transl_world_t = torch.as_tensor(transl_world_np, dtype=torch.float32)

                    mano_out = self._forward_mano(idx, side)
                    if mano_out is None:
                        continue
                    go_cam_t = mano_out["go_c"]
                    joints_cam = mano_out["joints_cam"]
                    kp_np = persp_project(joints_cam, cam_intr_np)
                    center = get_annot_center(kp_np)
                    scale = get_annot_scale(kp_np, scale_factor=1.5)

                    # Store world coordinates
                    pose_w[i, s_idx] = pose45
                    shape_w[i, s_idx] = shape
                    go_w[i, s_idx] = go_world_t
                    transl_w[i, s_idx] = transl_world_t

                    # Store camera coordinates (rotated if needed)
                    pose_c[i, s_idx] = pose45
                    shape_c[i, s_idx] = shape
                    go_c[i, s_idx] = go_cam_t
                    transl_c[i, s_idx] = torch.as_tensor(mano_out["transl_cam"], dtype=torch.float32)

                    kp2d[i, s_idx] = torch.as_tensor(kp_np, dtype=torch.float32)
                    bbx[i, s_idx] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)
                    hand_valid_mask[i, s_idx] = self._is_hand_valid(annot, side)

            metric_depth_first = self.get_depth(dataset_idxs[0])
            if metric_depth_first is None:
                print(f"[HOT3DClip] seq {seq_idx}: DA3 depth not found, skipping")
                continue
            try:
                metric_depth_first, metric_xyz_first = prepare_alignment_depth(metric_depth_first, self.depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({"seq_idx": seq_idx, "error": str(e)})
                print(f"[HOT3DClip] seq {seq_idx}: {e}, skipping")
                continue

            H, W = metric_depth_first.shape
            ff_cam_intr = cam_intr_np.copy()
            orig_w, orig_h = self.get_raw_img_size(dataset_idxs[0])

            # If image was rotated CW 90°, apply rotation to K first
            # Then scale for the resized image
            if rotation_applied == "cw90":
                # K rotation for CW 90°: fx'=fy, fy'=fx, cx'=height-1-cy, cy'=cx
                ff_cam_intr = np.array([
                    [ff_cam_intr[1, 1], 0.0, orig_h - 1 - ff_cam_intr[1, 2]],
                    [0.0, ff_cam_intr[0, 0], ff_cam_intr[0, 2]],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)

            if W != orig_w or H != orig_h:
                scale_x = W / orig_w
                scale_y = H / orig_h
                if rotation_applied == "cw90":
                    # After rotation, swap scaling for x and y since dimensions are swapped
                    ff_cam_intr[0, 0] *= scale_y
                    ff_cam_intr[1, 1] *= scale_x
                    ff_cam_intr[0, 2] *= scale_y
                    ff_cam_intr[1, 2] *= scale_x
                else:
                    ff_cam_intr[0, 0] *= scale_x
                    ff_cam_intr[1, 1] *= scale_y
                    ff_cam_intr[0, 2] *= scale_x
                    ff_cam_intr[1, 2] *= scale_y

            hand_verts, hand_faces = self._first_frame_hand_mesh(
                go_c=go_c[0],
                pose_c=pose_c[0],
                shape_c=shape_c[0],
                transl_c=transl_c[0],
            )
            obj_verts, obj_faces = self._first_frame_object_mesh(dataset_idxs[0])

            # Debug: print depth stats before alignment
            # print(f"[DEBUG] seq {seq_idx} | metric_depth: mean={metric_depth_first.mean():.4f}, min={metric_depth_first.min():.4f}, max={metric_depth_first.max():.4f}")
            # print(f"[DEBUG] seq {seq_idx} | H={H}, W={W}, orig_h={orig_h}, orig_w={orig_w}")
            # print(f"[DEBUG] seq {seq_idx} | ff_cam_intr fx={ff_cam_intr[0,0]:.2f}, fy={ff_cam_intr[1,1]:.2f}, cx={ff_cam_intr[0,2]:.2f}, cy={ff_cam_intr[1,2]:.2f}")
            if hand_verts is not None:
                min_z = hand_verts[:, 2].min()
                max_z = hand_verts[:, 2].max()
                # print(f"[DEBUG] seq {seq_idx} | hand_verts: shape={hand_verts.shape}, z range=[{min_z:.4f}, {max_z:.4f}]")
                if min_z < 0:
                    print(f"[WARNING] seq {seq_idx} | hand has vertices behind camera (z<0), will skip hand in alignment")
                    # Set hand_verts/hand_faces to None so only obj is used for alignment
                    hand_verts_use = None
                    hand_faces_use = None
                else:
                    hand_verts_use = hand_verts
                    hand_faces_use = hand_faces
            else:
                hand_verts_use = None
                hand_faces_use = None
            if obj_verts is not None:
                obj_min_z = obj_verts[:, 2].min()
                # print(f"[DEBUG] seq {seq_idx} | obj_verts: shape={obj_verts.shape}, z range=[{obj_min_z:.4f}, {obj_verts[:,2].max():.4f}]")
                if obj_min_z < 0:
                    print(f"[WARNING] seq {seq_idx} | obj has vertices behind camera (z<0), will skip obj in alignment")
                    obj_verts_use = None
                    obj_faces_use = None
                else:
                    obj_verts_use = obj_verts
                    obj_faces_use = obj_faces
            else:
                obj_verts_use = None
                obj_faces_use = None

            # Check if we have at least something to align
            if hand_verts_use is None and obj_verts_use is None:
                self.align_failed_seqs.append({"seq_idx": seq_idx, "error": "both hand and obj are behind camera"})
                print(f"[HOT3DClip] seq {seq_idx}: both hand and obj behind camera, skipping")
                continue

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
                print(f"[HOT3DClip] seq {seq_idx}: alignment failed - {align_result['error']}, skipping")
                continue

            # Visualization
            print(f"[HOT3DClip] seq {seq_idx}: scale={align_result['scale']:.6f}, overlap={align_result.get('overlap_count', 'N/A')}")
            # print(f"[DEBUG] rendered_depth: mean={align_result['rendered_depth'].mean():.4f}, min={align_result['rendered_depth'].min():.4f}, max={align_result['rendered_depth'].max():.4f}")
            # print(f"[DEBUG] aligned_depth: mean={align_result['aligned_depth'].mean():.4f}, min={align_result['aligned_depth'].min():.4f}, max={align_result['aligned_depth'].max():.4f}")
            if True:
                visualize_alignment(
                    metric_depth=metric_depth_first,
                    aligned_depth=align_result["aligned_depth"],
                    rendered_depth=align_result["rendered_depth"],
                    scale=align_result["scale"],
                    save_path=os.path.join(summary_dir, f"seq_{seq_idx}.png"),
                    show=False,
                )
                visualize_depth_detail(
                    align_result["aligned_depth"],
                    title=f"HOT3DCLIP seq_{seq_idx} Aligned Depth",
                    save_path=os.path.join(detail_dir, f"seq_{seq_idx}_aligned.png"),
                    show=False,
                )

            alignment_metrics = dict(align_result.get("metrics", {}))
            alignment_metrics.update({
                "dataset": "hot3dclip",
                "depth_source": self.depth_source,
                "seq_idx": int(seq_idx),
                "sequence_id": seq_meta["sequence_id"],
                "success": bool(align_result["success"]),
                "error": align_result["error"],
                "scale": float(align_result["scale"]),
            })
            alignment_metrics_records.append(alignment_metrics)
            # save_metrics_json(
            #     alignment_metrics,
            #     os.path.join(metrics_dir, f"seq_{seq_idx}.json"),
            # )

            xyzmap = build_aligned_xyz_map(
                aligned_depth=align_result["aligned_depth"],
                cam_intr=torch.as_tensor(ff_cam_intr, dtype=torch.float32),
                depth_source=self.depth_source,
                source_xyz_map=metric_xyz_first,
                scale=align_result["scale"],
                is_minimeter=False,
            )

            normed_T_w2c = normalize_T_w2c(T_w2c)
            clip_info = {
                "meta": {
                    "dataset_id": "hot3dclip",
                    "seq_idx": seq_idx,
                    "sequence_id": seq_meta["sequence_id"],
                    "hot3d_sequence_id": self.annotations[dataset_idxs[0]].get("hot3d_sequence_id"),
                    "length": length,
                    "handside": "both", # 存疑？
                    "is_ego": True,
                    "first_frame_idx": seq_meta.get("first_frame_idx"),
                    "first_timestamp_ns": seq_meta.get("first_timestamp_ns"),
                    "depth_path": self.get_depth_path(dataset_idxs[0]),
                    "shape_source": "__hand_shapes.json__/mano",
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
                "mask": {
                    "valid": True,
                    "bbx_xys": True,
                    "spv_incam_only": False,
                    "has_text": False,
                    "has_img_mask": has_img_mask,
                    "hand_valid_mask": hand_valid_mask,
                },
            }

            # Load hamer features and attach to clip_info
            hamer_data = self.load_hamer_features(seq_idx)
            if hamer_data is not None:
                f_imgseq = hamer_data["f_imgseq"]
                hamer_meta = hamer_data["hamer_meta"]
                if f_imgseq.shape[0] == length:
                    clip_info["f_imgseq"] = f_imgseq
                    clip_info["hamer_meta"] = hamer_meta
                    print(f"[HOT3DClip] seq {seq_idx}: attached hamer features shape {f_imgseq.shape}")
                else:
                    print(f"[HOT3DClip] seq {seq_idx}: hamer f_imgseq shape {f_imgseq.shape[0]} != length {length}, skipping")
                    has_img_mask = torch.zeros(F, dtype=torch.bool)
                    clip_info["mask"]["has_img_mask"] = has_img_mask
            else:
                has_img_mask = torch.zeros(F, dtype=torch.bool)
                clip_info["mask"]["has_img_mask"] = has_img_mask

            print(f"hot3dclip: {counter}")
            counter += 1
            if self.export_packages:
                self.export_root.mkdir(parents=True, exist_ok=True)
                h5_path = self.export_root / f"seq_{seq_idx}.h5"
                self._save_clip_to_hdf5(clip_info, h5_path)

            # Lightweight init: only keep light_weight_len sequences
            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    print(f"[HOT3DClip] Lightweight init: collected {self.light_weight_len} sequences, stopping early")
                    break

        # Save alignment metrics summary
        if alignment_metrics_records:
            save_metrics_csv(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.csv"))
            save_metrics_json(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.json"))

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

            # Dict fields as groups (mano_params_c, mano_params_w, mask, meta)
            for group_key in ["mano_params_c", "mano_params_w", "mask", "meta"]:
                if group_key in clip_info and isinstance(clip_info[group_key], dict):
                    grp = f.create_group(group_key)
                    for subkey, subvalue in clip_info[group_key].items():
                        if isinstance(subvalue, torch.Tensor):
                            grp.create_dataset(subkey, data=subvalue.numpy(), compression=compression)
                        elif isinstance(subvalue, (int, float, str, bool)):
                            grp.attrs[subkey] = subvalue

            # Other tensor fields (R_c2gv, gravity_vec, bbx_xys, K_fullimg, kp2d, cam_angvel, cam_tvel, T_w2c)
            tensor_keys = ["R_c2gv", "gravity_vec", "bbx_xys", "K_fullimg", "kp2d", "cam_angvel", "cam_tvel", "T_w2c"]
            for key in tensor_keys:
                if key in clip_info and isinstance(clip_info[key], torch.Tensor):
                    f.create_dataset(key, data=clip_info[key].numpy(), compression=compression)

    def _is_hand_valid(self, annot: dict[str, Any], side: str) -> bool:
        """Check if a hand has valid annotation (has bounding box and positive visibility)."""
        hand = annot["hands"].get(side)
        if not isinstance(hand, dict):
            return False
        visibility = hand.get("visibilities_modeled", {}).get("214-1")
        box = hand.get("boxes_amodal", {}).get("214-1")
        return box is not None and visibility is not None and float(visibility) > 0.0 # 合理吗

    def _get_sequence_mano_shape(self, sequence_dir: str | Path) -> np.ndarray:
        """Load sequence-level HOT3D MANO shape beta from __hand_shapes.json__."""
        seq_dir = str(sequence_dir)
        cached = self._sequence_shape_cache.get(seq_dir)
        if cached is not None:
            return cached

        shape = np.zeros(10, dtype=np.float32)
        shape_path = Path(sequence_dir) / "__hand_shapes.json__"
        if shape_path.exists():
            try:
                data = _load_json(shape_path)
                mano_shape = np.asarray(data.get("mano", []), dtype=np.float32).reshape(-1)
                if mano_shape.size >= 10:
                    shape = mano_shape[:10].astype(np.float32)
                else:
                    print(f"[HOT3DClip] invalid MANO shape in {shape_path}: expected 10 values, got {mano_shape.size}")
            except Exception as e:
                print(f"[HOT3DClip] failed to load MANO shape from {shape_path}: {e}")
        self._sequence_shape_cache[seq_dir] = shape
        return shape

    def _get_mano_shape_for_idx(self, idx: int) -> np.ndarray:
        sequence_id = self.annotations[idx]["sequence_id"]
        return self.sequence_mano_shapes.get(sequence_id, np.zeros(10, dtype=np.float32))

    def _rotate_wrist_pose_ccw90(self, global_orient: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotate wrist pose CCW 90° to match rotated image (HandInfra style).

        The preprocessing rotates the image CW 90°, so we rotate the coordinates CCW 90°.

        Args:
            global_orient: (3,) axis-angle in original camera coords
            trans: (3,) translation in original camera coords

        Returns:
            Rotated global_orient and trans
        """
        from scipy.spatial.transform import Rotation

        # CCW 90° rotation matrix
        R_sys = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)

        # Rotate translation
        trans_rotated = R_sys @ trans

        # Rotate global_orient
        R_hand = Rotation.from_rotvec(global_orient).as_matrix().astype(np.float32)
        R_new = R_sys @ R_hand
        global_orient_rotated = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

        return global_orient_rotated, trans_rotated

    def _rotate_T_w2c_ccw90(self, T_w2c: torch.Tensor) -> torch.Tensor:
        R_sys = torch.as_tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=T_w2c.dtype,
            device=T_w2c.device,
        )
        T_rot = T_w2c.clone()
        T_rot[:3, :3] = R_sys @ T_w2c[:3, :3]
        T_rot[:3, 3] = R_sys @ T_w2c[:3, 3]
        return T_rot

    def _get_wrist_pose(self, hand: dict[str, Any], cam_extr: np.ndarray, rotate_ccw90: bool = True,
                        idx: int = None, side: str = None) -> tuple[np.ndarray, np.ndarray]:
        """Get wrist pose from hand annotation (using only mano_pose.wrist_xform).

        Args:
            hand: Hand annotation dict
            cam_extr: Camera extrinsics (T_camera_from_world = inv(T_world_from_camera))
            rotate_ccw90: Whether to rotate CCW 90° (for rotated images)
            idx: Dataset index (needed for getting pose45)
            side: Hand side ('left' or 'right', needed for correct MANO layer)

        Returns:
            (global_orient, wrist_position) in camera coordinates (rotated if rotate_ccw90=True)
        """
        import torch

        # Get wrist_xform (MANO params in world coords)
        wrist_xform = hand.get("mano_pose", {}).get("wrist_xform", None)
        if not (isinstance(wrist_xform, list) and len(wrist_xform) >= 6):
            return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)

        # wrist_xform contains MANO params in world coordinates:
        # [0:3] = global_orient (world)
        # [3:6] = transl (MANO root position in world)
        go_world = np.asarray(wrist_xform[:3], dtype=np.float32)
        transl_world = np.asarray(wrist_xform[3:6], dtype=np.float32)

        # Get the correct MANO layer and pose45
        if idx is not None and side is not None:
            mano = self.mano_layer_left if side == "left" else self.mano_layer_right
            pose45 = torch.as_tensor(self._get_full_pose45(idx, side), dtype=torch.float32)
            shape = torch.as_tensor(self._get_mano_shape_for_idx(idx), dtype=torch.float32)
        else:
            # Fallback: use left hand with zero pose (less accurate)
            mano = self.mano_layer_left
            pose45 = torch.zeros(45, dtype=torch.float32)
            shape = torch.zeros(10, dtype=torch.float32)

        # Forward MANO in world coordinates to get joints[0] offset
        go_world_t = torch.as_tensor(go_world, dtype=torch.float32)
        theta_world = torch.cat([go_world_t, pose45])
        hand_out_world = mano(theta_world[None], shape[None])

        # Wrist position in world = transl + joints[0]
        wrist_world = transl_world + hand_out_world.joints[0, 0].detach().cpu().numpy()

        # Transform from world to camera coordinates
        R_cam_from_world = cam_extr[:3, :3]
        wrist_cam = R_cam_from_world @ wrist_world + cam_extr[:3, 3]

        # Transform rotation
        R_world = Rotation.from_rotvec(go_world).as_matrix().astype(np.float32)
        R_cam = R_cam_from_world @ R_world
        go_cam = Rotation.from_matrix(R_cam).as_rotvec().astype(np.float32)

        # Apply CCW 90° rotation if image was rotated CW 90°
        if rotate_ccw90:
            return self._rotate_wrist_pose_ccw90(go_cam, wrist_cam)
        return go_cam, wrist_cam


    def _get_full_pose45(self, idx: int, side: str) -> np.ndarray:
        key = (idx, side)
        cached = self._full_pose_cache.get(key)
        if cached is not None:
            return cached
        hand = self.annotations[idx]["hands"].get(side, {})
        pca = np.asarray(hand.get("mano_pose", {}).get("thetas", []), dtype=np.float32).reshape(-1)
        if pca.size == 0:
            full45 = np.zeros(45, dtype=np.float32)
        else:
            layer = self._smplx_mano[side]
            comps = layer.hand_components[: pca.shape[0]].detach().cpu().numpy()
            mean = layer.hand_mean.detach().cpu().numpy()
            full45 = mean + comps.T @ pca
            full45 = full45.astype(np.float32)
        self._full_pose_cache[key] = full45
        return full45

    def _forward_mano(self, idx: int, side: str) -> dict[str, Any]:
        """MANO forward propagation, returning camera-space joints, verts, transl, and kp2d.

        Args:
            idx: Dataset index.
            side: Hand side ('left' or 'right').

        Returns:
            Dict with keys: joints_cam, verts_cam, transl_cam, kp2d, go_c, pose45, shape.
            Returns None if hand data is missing.
        """
        annot = self.annotations[idx]
        hand = annot["hands"].get(side)
        if not isinstance(hand, dict):
            return None
        if hand.get("mano_pose", {}).get("wrist_xform") is None:
            return None

        cam_intr = self.get_cam_intr(idx)
        cam_extr = annot["cam_extr"]
        rotation_applied = annot.get("rotation_applied", "cw90")
        rotate_ccw90 = rotation_applied == "cw90"

        pose45 = torch.as_tensor(self._get_full_pose45(idx, side), dtype=torch.float32)
        shape = torch.as_tensor(self._get_mano_shape_for_idx(idx), dtype=torch.float32)

        # Get wrist pose (already in rotated camera coordinates if rotate_ccw90=True) TODO
        go_cam, wrist_c = self._get_wrist_pose(hand, cam_extr, rotate_ccw90=rotate_ccw90, idx=idx, side=side)
        
        wrist_xform = hand.get("mano_pose", {}).get("wrist_xform", None)
        go_world = np.asarray(wrist_xform[:3], dtype=np.float32)
        transl_world = np.asarray(wrist_xform[3:6], dtype=np.float32)
        R_world = Rotation.from_rotvec(go_world).as_matrix().astype(np.float32)
        R_cam = cam_extr[:3, :3] @ R_world
        go_c = Rotation.from_matrix(R_cam).as_rotvec().astype(np.float32)

        # 新计算的
        transl_c = cam_extr[:3, :3] @ transl_world + cam_extr[:3, 3]
        if rotate_ccw90:
            go_c, transl_c = self._rotate_wrist_pose_ccw90(go_c, transl_c)
        
        go_c_t = torch.as_tensor(go_c, dtype=torch.float32) # 新计算的go是一样的。
        theta_c = torch.cat([go_c_t, pose45])
        mano = self.mano_layer_left if side == "left" else self.mano_layer_right
        hand_out = mano(theta_c[None], shape[None])
        
        # 原来的拿来对比的
        transl_cam = wrist_c - hand_out.joints[0, 0].detach().cpu().numpy() # transl_c和这个不一样
        
        # global_orient_c, trans_c = get_c_rootparam(  # 把w转c 当成 c转w用的
        #                     torch.as_tensor(go_world[None], dtype=torch.float32),
        #                     torch.as_tensor(transl_world[None], dtype=torch.float32),
        #                     torch.as_tensor(cam_extr[None], dtype=torch.float32),
        #                     torch.zeros(1, 3),
        #                 )
        # global_orient_c, trans_c = self._rotate_wrist_pose_ccw90(global_orient_c[0].numpy(), trans_c[0].numpy())

        joints_cam = hand_out.joints[0].detach().cpu().numpy() + transl_cam
        verts_cam = hand_out.verts[0].detach().cpu().numpy() + transl_cam
        kp2d = persp_project(joints_cam, cam_intr)

        return {
            "joints_cam": joints_cam.astype(np.float32),
            "verts_cam": verts_cam.astype(np.float32),
            "transl_cam": transl_cam.astype(np.float32),
            "kp2d": kp2d.astype(np.float32),
            "go_c": go_c_t,
            "pose45": pose45,
            "shape": shape,
        }

    def _first_frame_hand_mesh(self, go_c, pose_c, shape_c, transl_c):
        all_verts = []
        all_faces = []
        offset = 0
        for side, s_idx in SIDE_TO_INDEX.items():
            mano = self.mano_layer_left if side == "left" else self.mano_layer_right
            theta = torch.cat([go_c[s_idx], pose_c[s_idx]])
            hand = mano(theta[None], shape_c[s_idx][None])
            verts = hand.verts[0].detach().cpu().numpy() + transl_c[s_idx].detach().cpu().numpy()
            faces = mano.th_faces.detach().cpu().numpy().astype(np.int32)
            all_verts.append(verts.astype(np.float32))
            all_faces.append(faces + offset)
            offset += verts.shape[0]
        return np.concatenate(all_verts, axis=0), np.concatenate(all_faces, axis=0)

    def _object_asset_candidates(self, annot: dict[str, Any], obj_id: str) -> list[Path]:
        candidates = []
        asset_roots = []
        if self.object_assets_root is not None:
            asset_roots.append(self.object_assets_root)
        source_clip = self.sequence_source_clips.get(annot["sequence_id"])
        if source_clip:
            asset_roots.append(Path(source_clip) / "assets")
        asset_roots.append(Path(annot["sequence_dir"]) / "assets")
        asset_roots.append(self.root / "assets")
        obj_names = [obj_id]
        if obj_id.isdigit():
            obj_names.append(f"obj_{int(obj_id):06d}")

        seen = set()
        for root in asset_roots:
            for obj_name in obj_names:
                path = root / f"{obj_name}.glb"
                if path in seen:
                    continue
                candidates.append(path)
                seen.add(path)
        return candidates

    def _load_object_mesh(self, annot: dict[str, Any], obj_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        cached = self._object_mesh_cache.get(obj_id)
        if cached is not None:
            return cached

        mesh_path = next((path for path in self._object_asset_candidates(annot, obj_id) if path.exists()), None)
        if mesh_path is None:
            return None

        mesh = trimesh.load(mesh_path, process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(getattr(mesh, "faces", np.zeros((0, 3), dtype=np.int32)), dtype=np.int32)
        if verts.size == 0 or faces.size == 0:
            return None

        cached = (verts, faces)
        self._object_mesh_cache[obj_id] = cached
        return cached

    def _first_frame_object_mesh(self, dataset_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        annot = self.annotations[dataset_idx]
        objects_path = Path(annot.get("objects_path", ""))
        if not objects_path.exists():
            return None, None

        try:
            objects_raw = _load_json(objects_path)
        except Exception:
            return None, None
        if not isinstance(objects_raw, dict):
            return None, None

        rotation_applied = annot.get("rotation_applied", "cw90")
        rotate_ccw90 = rotation_applied == "cw90"
        R_rotate = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)

        all_verts = []
        all_faces = []
        offset = 0
        for obj_key, records in objects_raw.items():
            if not isinstance(records, list) or not records:
                continue
            obj_entry = records[0]
            if not isinstance(obj_entry, dict):
                continue

            visibility = obj_entry.get("visibilities_modeled", {}).get("214-1")
            if visibility is not None and float(visibility) <= 0.0:
                continue

            obj_id = str(obj_entry.get("object_bop_id", obj_key))
            mesh = self._load_object_mesh(annot, obj_id)
            transform = obj_entry.get("T_world_from_object")
            if mesh is None or not isinstance(transform, dict):
                continue

            verts_can, faces = mesh
            T_world_from_object = _se3_from_quat_translation(transform)
            verts_world = SE3_transform(verts_can, T_world_from_object)
            verts_cam = SE3_transform(verts_world, annot["cam_extr"]).astype(np.float32)
            if rotate_ccw90:
                verts_cam = (R_rotate @ verts_cam.T).T.astype(np.float32)

            all_verts.append(verts_cam)
            all_faces.append(faces + offset)
            offset += verts_cam.shape[0]

        if not all_verts:
            return None, None
        return np.concatenate(all_verts, axis=0), np.concatenate(all_faces, axis=0)

    def get_depth_path(self, idx: int) -> str:
        annot = self.annotations[idx]
        return str(self.depth_root / annot["sequence_id"] / f"{annot['timestamp_ns']}.npy")

    def get_depth(self, idx: int):
        depth_path = Path(self.get_depth_path(idx))
        if not depth_path.exists():
            return None
        return np.load(depth_path).astype(np.float32)

    def get_image_path(self, idx):
        return self.annotations[idx]["image_path"]

    def get_image(self, idx):
        img = np.asarray(imageio.imread(self.get_image_path(idx)), dtype=np.uint8)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=-1)
        return img

    def get_image_mask(self, idx):
        h, w = self.get_image(idx).shape[:2]
        return np.ones((h, w), dtype=np.uint8)

    def get_raw_img_size(self, idx):
        img = self.get_image(idx)
        return (img.shape[1], img.shape[0])

    def get_cam_intr(self, idx):
        return self.annotations[idx]["cam_intr"].astype(np.float32)

    def get_extr_cam_world(self, idx):
        return self.annotations[idx]["cam_extr"].astype(np.float32)

    def get_cam_center(self, idx):
        intr = self.get_cam_intr(idx)
        return np.array([intr[0, 2], intr[1, 2]], dtype=np.float32)

    def get_hand_side(self, idx):
        return ("left", "right")

    def get_bbox_center_scale(self, idx):
        width, height = self.get_raw_img_size(idx)
        return np.array([width / 2.0, height / 2.0], dtype=np.float32), float(max(width, height))

    def get_sample_identifier(self, idx):
        annot = self.annotations[idx]
        return f"HOT3DClip_{annot['sequence_id']}_{annot['timestamp_ns']}"

    def get_mano_shape(self, idx):
        shape = self._get_mano_shape_for_idx(idx)
        return np.stack([shape, shape], axis=0).astype(np.float32)

    def get_joints_3d(self, idx):
        joints = []
        for side in ("left", "right"):
            mano_out = self._forward_mano(idx, side)
            if mano_out is not None:
                joints.append(mano_out["joints_cam"])
            else:
                joints.append(np.zeros((21, 3), dtype=np.float32))
        return np.stack(joints, axis=0).astype(np.float32)

    def get_verts_3d(self, idx):
        verts = []
        for side in ("left", "right"):
            mano_out = self._forward_mano(idx, side)
            if mano_out is not None:
                verts.append(mano_out["verts_cam"])
            else:
                verts.append(np.zeros((778, 3), dtype=np.float32))
        return np.stack(verts, axis=0).astype(np.float32)

    def get_joints_2d(self, idx):
        joints_3d = self.get_joints_3d(idx)
        cam_intr = self.get_cam_intr(idx)
        flat = joints_3d.reshape(-1, 3)
        return persp_project(flat, cam_intr).reshape(2, 21, 2).astype(np.float32)
