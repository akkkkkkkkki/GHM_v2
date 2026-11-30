import json
import os
import pickle
from pathlib import Path
from collections import defaultdict
from typing import Any

import cv2
import nvdiffrast.torch as dr
import numpy as np
import torch

from third_party.HandInfra.lib.datasets.dexycb import DexYCB
from third_party.HandInfra.lib.utils.transform import (
    get_annot_center,
    get_annot_scale,
    persp_project
)

from .align_utils import (
    align_depth_to_mesh,
    compute_depth_comparison_metrics,
    optimize_depth_scale,
    save_metrics_csv,
    save_metrics_json,
)
from .utils import (
    compute_cam_angvel,
    compute_cam_tvel,
    depth2xyz,
    get_R_c2gv,
    normalize_T_w2c,
    get_c_rootparam
)

DEFAULT_DA3_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/dexycb")
DEFAULT_DA3_JSON = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/DEXYCB_first_frame_adjusted.json")
DEFAULT_HAMER_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer/dexycb")


class DEXYCB(DexYCB):
    """
    Sequence-level DexYCB package dataset.

    The parent DexYCB dataset exposes one frame per item. This wrapper groups
    valid frames by original sequence and camera, then exports the package shape
    used by the other sequence datasets in this repository.
    """

    def __init__(self, cfg, export_packages: bool = False):
        super().__init__(cfg)
        self.export_packages = export_packages
        self.export_root = cfg.get(
            "EXPORT_ROOT",
            os.path.join(
                "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5",
                "dexycb",
                str(self.data_split),
            ),
        )
        self.resume_export = cfg.get("RESUME_EXPORT", True)
        if self.export_packages:
            os.makedirs(self.export_root, exist_ok=True)

        self.hamer_root = Path(cfg.get("HAMER_ROOT") or DEFAULT_HAMER_ROOT)
        self.hamer_mode = cfg.get("HAMER_MODE", "bbx")
        self.hdf5_compression = cfg.get("HDF5_COMPRESSION", "gzip")

        self.depth_root = Path(cfg.get("DEPTH_ROOT") or DEFAULT_DA3_ROOT)
        self.depth_align_target = cfg.get("DEPTH_ALIGN_TARGET", "render")
        if self.depth_align_target not in ("origin", "render"):
            raise ValueError(
                f"Unsupported DEPTH_ALIGN_TARGET: {self.depth_align_target}. "
                "Expected 'origin' or 'render'."
            )

        self.light_weight_init = cfg.get("LIGHT_WEIGHT_INIT", True)
        self.light_weight_len = cfg.get("LIGHT_WEIGHT_LEN", 1)
        self.min_motion_frames = cfg.get("MIN_MOTION_FRAMES", 60)
        self.adjust_first_frame = cfg.get("ADJUST_FIRST_FRAME", False)
        self.first_frame_min_ratio = cfg.get("FIRST_FRAME_MIN_RATIO", 1.0)
        self.first_frame_max_search = cfg.get("FIRST_FRAME_MAX_SEARCH", 50)
        self.hand_visible_min_ratio = cfg.get("HAND_VISIBLE_MIN_RATIO", 1e-6)
        self.annot_info_max_frames = cfg.get("ANNOT_INFO_MAX_FRAMES", 8)

        self.glctx = dr.RasterizeCudaContext() if torch.cuda.is_available() else None
        self.align_failed_seqs = []

        self.da3_json_path = Path(f"/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/da3/DEXYCB_{self.data_split}_first_frame_adjusted.json")

        self._build_cache()
        self._first_frame_mark()
        self._build_annot_info()
        self.export_da3_json()

    def __len__(self):
        if hasattr(self, "sequences"):
            return len(self.sequences)
        return len(getattr(self, "seq_info", []))

    def __getitem__(self, idx):
        return self.sequences[idx]

    def build_sequence(self):
        self._build_sequence()

    def _build_cache(self):
        self.sequence_cache_identifier = f"{self.cache_identifier}_sequences"
        self.sequence_cache_path = os.path.join("common", "cache", self.name, f"{self.sequence_cache_identifier}.pkl")
        os.makedirs(os.path.dirname(self.sequence_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.sequence_cache_path):
            with open(self.sequence_cache_path, "rb") as f:
                cached_data = pickle.load(f)
            self.seq_info = cached_data["seq_info"]
            self.seq2idxs = cached_data["seq2idxs"]
            return

        frames_per_seq = defaultdict(list)
        for dataset_idx, ori_idx in enumerate(self.sample_idxs):
            seq_id, cam_id, frame_id = self.dex_ycb._mapping[ori_idx]
            seq_name = self.dex_ycb._sequences[seq_id]
            cam_serial = self.dex_ycb._serials[cam_id]
            key = (seq_id, seq_name, cam_id, cam_serial)
            frames_per_seq[key].append((frame_id, dataset_idx))

        self.seq_info = []
        self.seq2idxs = {}
        seq_idx_counter = 0

        for (seq_id, seq_name, cam_id, cam_serial), frame_pairs in frames_per_seq.items():
            if not frame_pairs:
                continue
            frame_pairs = sorted(set(frame_pairs), key=lambda x: x[0])

            clips = []
            current = [frame_pairs[0]]
            for pair in frame_pairs[1:]:
                if pair[0] == current[-1][0] + 1:
                    current.append(pair)
                else:
                    clips.append(current)
                    current = [pair]
            clips.append(current)

            for clip_id, clip_pairs in enumerate(clips):
                frame_ids = [frame_id for frame_id, _ in clip_pairs]
                dataset_idxs = [idx for _, idx in clip_pairs]
                clip_key = f"{seq_name}/{cam_serial}/validclip_{clip_id}"
                clip_meta = {
                    "seq_idx": seq_idx_counter,
                    "seq_id_raw": seq_id,
                    "seq_name": seq_name,
                    "cam_id_raw": cam_id,
                    "cam_serial": cam_serial,
                    "clip_id": seq_idx_counter,
                    "clip_key": clip_key,
                    "source_key": f"{seq_name}/{cam_serial}",
                    "source_clip_id": clip_id,
                    "frame_ids": frame_ids,
                    "frame_idxs": dataset_idxs,
                    "length": len(dataset_idxs),
                }
                self.seq_info.append(clip_meta)
                self.seq2idxs[seq_idx_counter] = dataset_idxs
                seq_idx_counter += 1

        if self.adjust_first_frame:
            self._adjust_clips_first_frame(
                min_ratio=self.first_frame_min_ratio,
                max_search=self.first_frame_max_search,
            )

        if self.use_cache:
            with open(self.sequence_cache_path, "wb") as f:
                pickle.dump({"seq_info": self.seq_info, "seq2idxs": self.seq2idxs}, f)

    def _adjust_clips_first_frame(self, min_ratio=1.0, max_search=50):
        print(f"\n{'=' * 70}")
        print(f"[{self.name}] 调整第一帧手部可见性")
        print(f"{'=' * 70}")
        print(f"阈值: {min_ratio * 100:.0f}%, 最大搜索: {max_search} 帧")

        adjusted_count = 0
        removed_count = 0
        original_clip_count = len(self.seq_info)
        new_seq_info = []
        new_seq2idxs = {}
        new_seq_idx_counter = 0
        H, W = self.raw_size[1], self.raw_size[0]

        for clip_meta in self.seq_info:
            old_seq_idx = clip_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[old_seq_idx]
            best_offset = None
            search_len = min(len(dataset_idxs), max_search)

            for offset in range(search_len):
                idx = dataset_idxs[offset]
                try:
                    joints2d = self.get_joints_2d(idx)
                    center = get_annot_center(joints2d)
                    scale = get_annot_scale(joints2d, scale_factor=1.0)
                    ratio = self._bbox_inside_ratio(center[0], center[1], scale, H, W)
                except Exception:
                    ratio = 0.0

                if ratio >= min_ratio:
                    best_offset = offset
                    break

            if best_offset is None:
                removed_count += 1
                continue

            if best_offset > 0:
                adjusted_count += 1

            new_dataset_idxs = dataset_idxs[best_offset:]
            new_clip_meta = clip_meta.copy()
            original_seq_idx = int(clip_meta.get("original_seq_idx", old_seq_idx))
            prev_first_frame_offset = int(clip_meta.get("first_frame_offset", 0))
            new_clip_meta["seq_idx"] = new_seq_idx_counter
            new_clip_meta["original_seq_idx"] = original_seq_idx
            new_clip_meta["hamer_seq_idx"] = int(clip_meta.get("hamer_seq_idx", original_seq_idx))
            new_clip_meta["first_frame_offset"] = prev_first_frame_offset + int(best_offset)
            new_clip_meta["frame_idxs"] = new_dataset_idxs
            new_clip_meta["frame_ids"] = clip_meta["frame_ids"][best_offset:]
            new_clip_meta["length"] = len(new_dataset_idxs)
            new_seq_info.append(new_clip_meta)
            new_seq2idxs[new_seq_idx_counter] = new_dataset_idxs
            new_seq_idx_counter += 1

        self.seq_info = new_seq_info
        self.seq2idxs = new_seq2idxs

        print(f"原始 clips: {original_clip_count}")
        print(f"调整后的 clips: {adjusted_count}")
        print(f"移除的 clips: {removed_count}")
        print(f"保留的 clips: {len(self.seq_info)}")
        print(f"{'=' * 70}\n")

    @staticmethod
    def _bbox_inside_ratio(cx, cy, scale, H, W):
        half = float(scale) / 2.0
        left, right = float(cx) - half, float(cx) + half
        top, bottom = float(cy) - half, float(cy) + half
        inter_left, inter_right = max(0.0, left), min(float(W), right)
        inter_top, inter_bottom = max(0.0, top), min(float(H), bottom)
        if inter_right <= inter_left or inter_bottom <= inter_top or scale <= 0:
            return 0.0
        return ((inter_right - inter_left) * (inter_bottom - inter_top)) / float(scale * scale)

    def _build_sequence(self):
        self.sequences = []
        align_root = os.path.join("align_vis", "dexycb")
        summary_dir = os.path.join(align_root, "summary")
        detail_dir = os.path.join(align_root, "detail")
        metrics_dir = os.path.join(align_root, "metrics")
        if not self.export_packages:
            os.makedirs(summary_dir, exist_ok=True)
            os.makedirs(detail_dir, exist_ok=True)
            os.makedirs(metrics_dir, exist_ok=True)

        alignment_metrics_records = []
        counter = 0

        for clip_meta in self.seq_info:
            seq_idx = clip_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[seq_idx]
            length = clip_meta["length"]
            if length < self.min_motion_frames:
                continue

            save_path = os.path.join(self.export_root, f"seq_{seq_idx}.h5")
            if self.export_packages and self.resume_export and os.path.exists(save_path):
                print(f"dexycb: skip existing {seq_idx}")
                continue

            hand_side = self.get_hand_side(dataset_idxs[0])
            side_idx = 0 if hand_side == "left" else 1
            meta = {
                "dataset_id": "dexycb",
                "seq_idx": seq_idx,
                "seq_id": clip_meta["seq_name"],
                "clip_id": clip_meta["clip_id"],
                "clip_key": clip_meta["clip_key"],
                "source_key": clip_meta["source_key"],
                "cam_serial": clip_meta["cam_serial"],
                "length": length,
                "handside": hand_side,
                "is_ego": False,
                "obj_id": self.get_obj_id(dataset_idxs[0]),
            }
            mask_info = {
                "valid": True,
                "bbx_xys": True, # 意思是有bbx mask
                "spv_incam_only": False,
                "has_text": False,
            }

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
            has_img_mask = torch.zeros(F, dtype=torch.bool)
            has_bbx_mask = torch.zeros(F, S, dtype=torch.bool)
            gravity_vec = torch.tensor([0, 0, -1], dtype=torch.float32) # 好像是z up

            cam_intr_np = self.get_cam_intr(dataset_idxs[0])
            cam_intr = torch.as_tensor(cam_intr_np, dtype=torch.float32)
            first_img = torch.as_tensor(self.get_image(dataset_idxs[0]), dtype=torch.uint8)

            for i, idx in enumerate(dataset_idxs):
                mano_pose_c = torch.as_tensor(self.get_mano_pose(idx), dtype=torch.float32)
                mano_shape = torch.as_tensor(self.get_mano_shape(idx), dtype=torch.float32)
                label = np.load(self.dex_ycb[self.sample_idxs[idx]]["label_file"])
                transl_c_i = torch.as_tensor(label["pose_m"][0, 48:], dtype=torch.float32)
                T_w2c_i = torch.as_tensor(self.get_extr_cam_world(idx), dtype=torch.float32)

                go_c[i, side_idx] = mano_pose_c[:3]
                pose_c[i, side_idx] = mano_pose_c[3:]
                shape_c[i, side_idx] = mano_shape
                transl_c[i, side_idx] = transl_c_i
                T_w2c[i] = T_w2c_i

                T_c2w_i = torch.linalg.inv(T_w2c_i)
                go_w_i, transl_w_i = get_c_rootparam(
                    go_c[i, side_idx][None],
                    transl_c_i[None],
                    T_c2w_i[None],
                    torch.zeros(3, dtype=torch.float32,
                    device=transl_c_i.device),
                )
                go_w[i, side_idx] = go_w_i[0]
                pose_w[i, side_idx] = pose_c[i, side_idx]
                shape_w[i, side_idx] = mano_shape
                transl_w[i, side_idx] = transl_w_i[0]

                frame_hand_visible = False
                try:
                    joints2d = self.get_joints_2d(idx)
                    center = get_annot_center(joints2d)
                    scale_visible = get_annot_scale(joints2d, scale_factor=1.0)
                    visible_ratio = self._bbox_inside_ratio(
                        center[0],
                        center[1],
                        scale_visible,
                        self.raw_size[1],
                        self.raw_size[0],
                    )
                    frame_hand_visible = visible_ratio >= self.hand_visible_min_ratio
                    if frame_hand_visible:
                        scale = get_annot_scale(joints2d, scale_factor=1.5)
                        bbx[i, side_idx] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)
                        kp2d[i, side_idx] = torch.as_tensor(joints2d, dtype=torch.float32)
                except Exception:
                    frame_hand_visible = False

                hand_valid_mask[i, side_idx] = frame_hand_visible # 确实是这样的，手如果没有的话annot也不对。。。
                has_img_mask[i] = frame_hand_visible
                has_bbx_mask[i, side_idx] = frame_hand_visible

            normed_T_w2c = normalize_T_w2c(T_w2c)
            cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])
            cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])
            R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)

            xyzmap = self._build_first_frame_xyzmap(
                dataset_idxs[0],
                clip_meta,
                cam_intr,
                summary_dir,
                detail_dir,
                metrics_dir,
                alignment_metrics_records,
                bbx[0, 0][2] != 0 or bbx[0, 1][2] != 0,
            )
            if xyzmap is None:
                continue

            mask_info["hand_valid_mask"] = hand_valid_mask
            mask_info["has_img_mask"] = has_img_mask
            mask_info["has_bbx_mask"] = has_bbx_mask
            clip_info = {
                "meta": meta,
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
                "first_img": first_img,
                "xyzmap": xyzmap,
                "kp2d": kp2d,
                "cam_angvel": cam_angvel,
                "cam_tvel": cam_tvel,
                "T_w2c": normed_T_w2c,
                "mask": mask_info,
            }

            hamer_data = self.load_hamer_features(clip_meta, expected_length=length)
            if hamer_data is not None:
                f_imgseq = hamer_data["f_imgseq"]
                if int(f_imgseq.shape[0]) == length:
                    clip_info["f_imgseq"] = f_imgseq
                    clip_info["hamer_meta"] = hamer_data["hamer_meta"]
                    print(f"[DEXYCB] seq {seq_idx}: attached hamer features shape {tuple(f_imgseq.shape)}")
                else:
                    print(
                        f"[DEXYCB] seq {seq_idx}: hamer f_imgseq length "
                        f"{int(f_imgseq.shape[0])} != package length {length}, skipping"
                    )
                    clip_info["mask"]["has_img_mask"] = torch.zeros(F, dtype=torch.bool)
                    continue
            else:
                clip_info["mask"]["has_img_mask"] = torch.zeros(F, dtype=torch.bool)
                continue

            clip_info["join_key"] = str(seq_idx)
            # clip_info["caption"] = ""
            # clip_info["has_text"] = False

            if self.export_packages:
                os.makedirs(self.export_root, exist_ok=True)
                self._save_clip_to_hdf5(
                    clip_info,
                    Path(save_path),
                    compression=self.hdf5_compression,
                )

            print(f"dexycb: {counter}")
            counter += 1

            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    break

        failed_path = os.path.join("common", "cache", self.name, "align_failed_dexycb.json")
        if self.align_failed_seqs:
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            with open(failed_path, "w") as f:
                json.dump(self.align_failed_seqs, f, indent=2)
            print(f"[DEXYCB] Saved {len(self.align_failed_seqs)} failed alignments to {failed_path}")

        save_metrics_csv(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.csv"))
        save_metrics_json(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.json"))

    def load_hamer_features(
        self,
        seq_info_or_idx: dict[str, Any] | int,
        expected_length: int | None = None,
    ) -> dict[str, Any] | None:
        """Load construct_dict.py HaMeR output for one DexYCB sequence."""
        if isinstance(seq_info_or_idx, dict):
            clip_meta = seq_info_or_idx
            seq_idx = int(clip_meta["seq_idx"])
            hamer_seq_idx = int(clip_meta.get("hamer_seq_idx", clip_meta.get("original_seq_idx", seq_idx)))
            has_explicit_offset = "first_frame_offset" in clip_meta
            first_frame_offset = int(clip_meta.get("first_frame_offset", 0))
            expected_length = int(expected_length if expected_length is not None else clip_meta["length"])
        else:
            seq_idx = int(seq_info_or_idx)
            hamer_seq_idx = seq_idx
            has_explicit_offset = False
            first_frame_offset = 0
            expected_length = int(expected_length) if expected_length is not None else None

        hamer_path = self.hamer_root / str(self.data_split) / self.hamer_mode / f"{hamer_seq_idx}.pt"
        if not hamer_path.exists():
            print(f"[DEXYCB] hamer features not found: {hamer_path}")
            return None

        try:
            hamer_data = torch.load(hamer_path, map_location="cpu", weights_only=False)
            f_imgseq = hamer_data.get("f_imgseq")
            if not torch.is_tensor(f_imgseq) or f_imgseq.ndim != 3:
                print(f"[DEXYCB] hamer features missing/invalid f_imgseq: {hamer_path}")
                return None

            hamer_meta = hamer_data.get("hamer_meta", hamer_data.get("meta", {}))
            hamer_len = int(f_imgseq.shape[0])
            if expected_length is not None:
                if (
                    not has_explicit_offset
                    and first_frame_offset == 0
                    and hamer_len > int(expected_length)
                ):
                    first_frame_offset = hamer_len - int(expected_length)
                    print(
                        f"[DEXYCB] seq {seq_idx}: inferred hamer offset {first_frame_offset} "
                        f"from hamer length {hamer_len} - package length {expected_length}"
                    )
                slice_end = first_frame_offset + int(expected_length)
                if first_frame_offset < 0:
                    print(
                        f"[DEXYCB] seq {seq_idx}: invalid hamer offset "
                        f"{first_frame_offset}, skipping"
                    )
                    return None
                if hamer_len < slice_end:
                    print(
                        f"[DEXYCB] seq {seq_idx}: hamer length {hamer_len} cannot cover "
                        f"offset {first_frame_offset} + package length {expected_length}, skipping"
                    )
                    return None
                if first_frame_offset != 0 or hamer_len != expected_length:
                    print(
                        f"[DEXYCB] seq {seq_idx}: slicing hamer seq {hamer_seq_idx} "
                        f"[{first_frame_offset}:{slice_end}] from length {hamer_len}"
                )
                f_imgseq = f_imgseq[first_frame_offset:slice_end]
                hamer_meta = self._slice_hamer_meta(hamer_meta, first_frame_offset, slice_end)
                if int(f_imgseq.shape[0]) != int(expected_length):
                    print(
                        f"[DEXYCB] seq {seq_idx}: sliced hamer length {int(f_imgseq.shape[0])} "
                        f"!= package length {expected_length}, skipping"
                    )
                    return None

            return {
                "f_imgseq": f_imgseq.detach().cpu(),
                "hamer_meta": hamer_meta,
            }
        except Exception as exc:
            print(f"[DEXYCB] failed to load hamer features: {hamer_path}, error: {exc}")
            return None

    @staticmethod
    def _slice_hamer_meta(hamer_meta: Any, start: int, end: int) -> Any:
        if isinstance(hamer_meta, (list, tuple)):
            return list(hamer_meta[start:end])
        if isinstance(hamer_meta, dict):
            sliced = []
            for old_idx in range(start, end):
                if old_idx in hamer_meta:
                    sliced.append(hamer_meta[old_idx])
                elif str(old_idx) in hamer_meta:
                    sliced.append(hamer_meta[str(old_idx)])
                else:
                    return hamer_meta
            return sliced
        return hamer_meta

    def _save_clip_to_hdf5(
        self,
        clip_info: dict[str, Any],
        h5_path: Path,
        compression: str = "gzip",
    ) -> None:
        """Save a DexYCB clip package as a real HDF5 file."""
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

        os.replace(tmp_path, h5_path)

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
            return {str(k): DEXYCB._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [DEXYCB._jsonable(item) for item in value]
        return str(value)

    def _build_first_frame_xyzmap(
        self,
        ff_idx,
        clip_meta,
        cam_intr,
        summary_dir,
        detail_dir,
        metrics_dir,
        alignment_metrics_records,
        has_hand,
    ):
        metric_depth = self.get_metric_depth(ff_idx)
        if metric_depth is None:
            self.align_failed_seqs.append({
                "seq_idx": clip_meta["seq_idx"],
                "clip_id": clip_meta["clip_id"],
                "error": "metric_depth is None",
            })
            return None

        raw_metric_depth_shape = list(np.asarray(metric_depth).shape)

        if self.depth_align_target == "origin":
            origin_depth = self.get_origin_depth(ff_idx)
            if origin_depth is None:
                self.align_failed_seqs.append({
                    "seq_idx": clip_meta["seq_idx"],
                    "clip_id": clip_meta["clip_id"],
                    "error": "origin_depth is None",
                })
                return None

            metric_depth = self._resize_depth_like(metric_depth, origin_depth) # 先把da3 resize到origin_depth

            md = np.asarray(metric_depth, dtype=np.float32)
            od = np.asarray(origin_depth, dtype=np.float32)
            valid_overlap = np.isfinite(md) & (md > 0) & np.isfinite(od) & (od > 0)
            origin_valid_count = int((np.isfinite(od) & (od > 0)).sum())
            overlap_count = int(valid_overlap.sum())
            if origin_valid_count == 0 or overlap_count == 0:
                error = f"Insufficient origin/DA3 overlap: {overlap_count}/{origin_valid_count}"
                self.align_failed_seqs.append({
                    "seq_idx": clip_meta["seq_idx"],
                    "clip_id": clip_meta["clip_id"],
                    "error": error,
                })
                print(f"[DEXYCB] {error}")
                return None

            try:
                scale_result = optimize_depth_scale(
                    metric_depth=md,
                    rendered_depth=od,
                    mask=valid_overlap,
                    verbose=False,
                )
                scale = float(scale_result["scale"])
                aligned_depth_np = scale * md
                before_metrics = compute_depth_comparison_metrics(md, od, prefix="origin_before")
                after_metrics = compute_depth_comparison_metrics(aligned_depth_np, od, prefix="origin_after")
                align_result = {
                    "aligned_depth": aligned_depth_np,
                    "target_depth": od,
                    "scale": scale,
                    "success": True,
                    "error": None,
                    "overlap_count": overlap_count,
                    "init_scale": scale_result.get("init_scale"),
                    "metrics": {**before_metrics, **after_metrics},
                }
            except Exception as e:
                align_result = {
                    "aligned_depth": md,
                    "target_depth": od,
                    "scale": 1.0,
                    "success": False,
                    "error": f"Optimization failed: {str(e)}",
                    "overlap_count": overlap_count,
                    "metrics": {},
                }
        else:
            if self.glctx is None:
                error = "CUDA is unavailable; nvdiffrast depth alignment cannot run"
                self.align_failed_seqs.append({
                    "seq_idx": clip_meta["seq_idx"],
                    "clip_id": clip_meta["clip_id"],
                    "error": error,
                })
                print(f"[DEXYCB] {error}")
                return None

            ff_hand_verts = self.get_verts_3d(ff_idx)
            ff_hand_faces = self.get_hand_faces(ff_idx) if has_hand else None
            obj_verts_can = self.get_obj_verts_can(ff_idx)
            obj_faces = self.get_obj_faces(ff_idx)
            obj_transf = self.get_obj_transf(ff_idx)
            obj_verts_h = np.concatenate(
                [obj_verts_can, np.ones((obj_verts_can.shape[0], 1), dtype=np.float32)],
                axis=1,
            )
            obj_verts_cam = (obj_transf @ obj_verts_h.T).T[:, :3].astype(np.float32)

            H, W = metric_depth.shape
            render_cam_intr = cam_intr.numpy().copy()
            orig_w, orig_h = self.get_raw_img_size(ff_idx)
            if W != orig_w or H != orig_h:
                scale_x = W / orig_w
                scale_y = H / orig_h
                render_cam_intr[0, 0] *= scale_x
                render_cam_intr[1, 1] *= scale_y
                render_cam_intr[0, 2] *= scale_x
                render_cam_intr[1, 2] *= scale_y
                # print(f"[DEXYCB] Scaled render intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")

            align_result = align_depth_to_mesh(
                metric_depth=metric_depth,
                hand_verts=ff_hand_verts,
                hand_faces=ff_hand_faces,
                obj_verts=obj_verts_cam,
                obj_faces=obj_faces,
                K=render_cam_intr,
                H=H,
                W=W,
                glctx=self.glctx,
                verbose=False,
            )
            align_result["target_depth"] = align_result["rendered_depth"]

        clip_id_safe = str(clip_meta["clip_id"])
        if False:
            from .align_utils import visualize_alignment, visualize_depth_detail
            
            visualize_alignment(
                metric_depth=metric_depth,
                aligned_depth=align_result["aligned_depth"],
                rendered_depth=align_result["target_depth"],
                scale=align_result["scale"],
                save_path=os.path.join(summary_dir, f"{clip_id_safe}.png"),
                show=False,
            )
            visualize_depth_detail(
                align_result["aligned_depth"],
                title=f"DEXYCB {clip_id_safe} Aligned Depth",
                save_path=os.path.join(detail_dir, f"{clip_id_safe}_aligned.png"),
                show=False,
            )
            alignment_metrics = dict(align_result.get("metrics", {}))
            alignment_metrics.update({
                "dataset": "dexycb",
                "depth_source": f"da3_aligned_to_{self.depth_align_target}_depth",
                "seq_idx": int(clip_meta["seq_idx"]),
                "sequence_key": clip_meta["clip_key"],
                "success": bool(align_result["success"]),
                "error": align_result["error"],
                "scale": float(align_result["scale"]),
                "overlap_count": int(align_result.get("overlap_count", 0)),
                "raw_metric_depth_shape": raw_metric_depth_shape,
                "metric_depth_shape": list(np.asarray(metric_depth).shape),
                "target_depth_shape": list(np.asarray(align_result["target_depth"]).shape),
            })
            alignment_metrics_records.append(alignment_metrics)
            save_metrics_json(alignment_metrics, os.path.join(metrics_dir, f"{clip_id_safe}.json"))

        if not align_result["success"]:
            self.align_failed_seqs.append({
                "seq_idx": clip_meta["seq_idx"],
                "clip_id": clip_meta["clip_id"],
                "error": align_result["error"],
            })
            print(f"[DEXYCB] Alignment failed for {clip_meta['clip_id']}: {align_result['error']}")
            return None

        aligned_depth = torch.as_tensor(align_result["aligned_depth"], dtype=torch.float32)
        xyz_cam_intr = cam_intr.clone()
        H, W = aligned_depth.shape
        orig_w, orig_h = self.get_raw_img_size(ff_idx)
        if W != orig_w or H != orig_h:
            scale_x = W / orig_w
            scale_y = H / orig_h
            xyz_cam_intr[0, 0] *= scale_x
            xyz_cam_intr[1, 1] *= scale_y
            xyz_cam_intr[0, 2] *= scale_x
            xyz_cam_intr[1, 2] *= scale_y
            print(f"[DEXYCB] Scaled xyz intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")
        xyzmap, _ = depth2xyz(aligned_depth, xyz_cam_intr, is_minimeter=False)
        return xyzmap

    def get_metric_depth(self, idx):
        """Read DA3 metric depth for the frame."""
        color_path = self.get_image_path(idx)
        color_path_obj = Path(color_path)

        # Get relative path from DexYCB root
        rel_path = color_path_obj.relative_to(self.dex_ycb._data_dir)
        da3_path = self.depth_root / rel_path.parent / f"{color_path_obj.stem}.npy"

        if not da3_path.exists():
            print(f"[DEXYCB.get_metric_depth] DA3 depth not found: {da3_path}")
            return None
        depth = np.load(da3_path)
        return depth.astype(np.float32)

    def get_origin_depth(self, idx):
        """Read DexYCB aligned_depth_to_color PNG depth in meters."""
        color_path = self.get_image_path(idx)
        depth_path = color_path.replace("color_", "aligned_depth_to_color_")
        depth_path = os.path.splitext(depth_path)[0] + ".png"
        if not os.path.exists(depth_path):
            print(f"[DEXYCB.get_origin_depth] depth file not found: {depth_path}")
            return None
        depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth is None:
            print(f"[DEXYCB.get_origin_depth] failed to read depth file: {depth_path}")
            return None
        return depth.astype(np.float32) / 1000.0

    @staticmethod
    def _resize_depth_like(depth, target_depth):
        depth = np.asarray(depth, dtype=np.float32)
        target_depth = np.asarray(target_depth, dtype=np.float32)
        if depth.shape == target_depth.shape:
            return depth

        target_h, target_w = target_depth.shape
        valid = np.isfinite(depth) & (depth > 0)
        resized = cv2.resize(
            np.where(valid, depth, 0.0).astype(np.float32),
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )
        resized_valid = cv2.resize(
            valid.astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        resized[~resized_valid] = 0.0
        return resized.astype(np.float32)

    def get_hand_faces(self, idx):
        side = self.get_hand_side(idx)
        mano_layer = self.dexycb_mano_left if side == "left" else self.dexycb_mano_right
        return np.array(mano_layer.get_mano_closed_faces()).astype(np.int64)

    def _first_frame_mark(self):
        self.points_cache_idtf = f"{self.cache_identifier}_points"
        self.points_cache_path = os.path.join("common", "cache", self.name, f"{self.points_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.points_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.points_cache_path):
            with open(self.points_cache_path, "rb") as f:
                self.points = pickle.load(f)["points"]
            return

        points = {}
        for clip_meta in self.seq_info:
            seq_idx = clip_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[seq_idx]
            if not dataset_idxs:
                continue

            idx0 = dataset_idxs[0]
            obj_verts = self.get_obj_verts_can(idx0)
            obj_center_can = obj_verts.mean(axis=0)
            obj_transf = self.get_obj_transf(idx0)
            obj_center_h = np.concatenate([obj_center_can, np.ones(1, dtype=np.float32)])
            obj_center_cam = (obj_transf @ obj_center_h)[:3][None]
            xy = persp_project(obj_center_cam, self.get_cam_intr(idx0))[0].astype(np.float32)
            raw_w, raw_h = self.get_raw_img_size(idx0)
            points[seq_idx] = torch.as_tensor(xy / np.array([raw_w, raw_h], dtype=np.float32), dtype=torch.float32)

        self.points = points
        if self.use_cache:
            with open(self.points_cache_path, "wb") as f:
                pickle.dump({"points": self.points}, f)

    def _collect_hand_bbx_for_idx(self, dataset_idx):
        try:
            joints2d = self.get_joints_2d(dataset_idx)
            x_min, y_min = joints2d.min(axis=0)
            x_max, y_max = joints2d.max(axis=0)
            pad = 20.0
            bbox = [
                float(x_min - pad),
                float(y_min - pad),
                float(x_max + pad),
                float(y_max + pad),
            ]
        except Exception:
            bbox = None

        side = self.get_hand_side(dataset_idx)
        result = {"lh": None, "rh": None}
        result["lh" if side == "left" else "rh"] = bbox
        return result

    def _build_annot_info(self):
        dataset_name = "dexycb"
        annot_info_dir = os.path.join("annot_frames_info", str(self.data_split))
        os.makedirs(annot_info_dir, exist_ok=True)
        self.annot_info_path = os.path.join(annot_info_dir, f"{dataset_name}.json")

        if os.path.exists(self.annot_info_path):
            with open(self.annot_info_path, "r") as f:
                self.annot_info = json.load(f)
            return

        annot_info = {}
        for clip_meta in self.seq_info:
            seq_idx = clip_meta["seq_idx"]
            dataset_idxs = self.seq2idxs.get(seq_idx, [])
            if not dataset_idxs or seq_idx not in self.points:
                continue

            max_frames = min(self.annot_info_max_frames, len(dataset_idxs))
            selected_offsets = np.linspace(0, len(dataset_idxs) - 1, max_frames, dtype=int)
            selected_idxs = [dataset_idxs[i] for i in selected_offsets]
            xy = self.points[seq_idx]
            obj_id = self.get_obj_id(dataset_idxs[0])
            obj_name = str(obj_id)

            annot_info[str(clip_meta["clip_id"])] = {
                "obj_name": obj_name,
                "ratio": xy.tolist() if hasattr(xy, "tolist") else [float(xy[0]), float(xy[1])],
                "handside": self.get_hand_side(dataset_idxs[0]),
                "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                "frame_paths": [str(self.get_image_path(i)) for i in selected_idxs],
                "seq_id": clip_meta["seq_name"],
                "clip_id": clip_meta["clip_id"],
                "clip_key": clip_meta["clip_key"],
                "source_key": clip_meta["source_key"],
                "has_text": False,
            }

        self.annot_info = annot_info
        with open(self.annot_info_path, "w") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def export_da3_json(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else self.da3_json_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for seq_meta in self.seq_info:
            dataset_idxs = self.seq2idxs[seq_meta["seq_idx"]]
            if not dataset_idxs:
                continue
            annot_idx = dataset_idxs[0]
            K = self.get_cam_intr(annot_idx)
            files.append({
                "rgb": self.get_image_path(annot_idx),
                "sequence_id": seq_meta["seq_name"],
                "timestamp_ns": 0,
                "frame_idx": int(seq_meta["frame_ids"][0]) if seq_meta["frame_ids"] else 0,
                "first_frame_offset": int(seq_meta.get("first_frame_offset", 0)),
                "cam_in": [float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2])],
            })
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"files": files}, f, indent=2)
        return out_path
