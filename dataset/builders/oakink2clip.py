import os
import pickle
import json
import hashlib
import ast
from collections import defaultdict
from urllib.parse import quote
from pathlib import Path

from PIL.ImageOps import scale
import cv2
import torch
import dashscope
import numpy as np
import nvdiffrast.torch as dr

from third_party.HandInfra.lib.utils.transform import (
    persp_project,
    get_annot_center,
    get_annot_scale,
    quat_to_rotmat,
    rotmat_to_aa,
    quat_to_aa,
    get_annot_center_scale_seq,
)
from .utils import (
    get_R_c2gv,
    get_c_rootparam,
    compute_cam_angvel,
    compute_cam_tvel,
    normalize_T_w2c,
    invert_se3_batch,
    get_valid_mask,
)
from .align_utils import (
    align_depth_to_mesh,
    prepare_alignment_depth,
    build_aligned_xyz_map,
    save_metrics_csv,
    save_metrics_json,
)

from third_party.HandInfra.lib.datasets.oakink2_hho import OakInk2Bimanual, REV_CAMERA_DEF

low_system_prompt = """
    你是一个视觉文本标记大师。我希望你能够根据我提供的每一份信息，输出一句文字描述。
    以下是对该任务的具体描述：
    我会给你一张初始状态的图片，会操作到的物体及其图片坐标，进行的操作步骤的描述。操作只发生在给出的物体之间。
    你需要输出一段合理流畅的人手对该操作的文字描述. 
    
    要求：
    1. 对序列的描述不得漏掉任何信息。!!不可输出任何其他内容!!, 保持在100字以内。
    2. 文字描述中一旦涉及到某具体物体时, 需要通过阅读图片对该物体做出详细的外观描述。
    3. 不得加入任何未知信息，所有的描述必须带有精确信息，例如"一个位置"这样模糊的词不能要。
    4. 不得加入任何你的主观评价和推测，只需要对手操作物体的这个过程进行描述即可。
    5. 不需要任何关于操作者的描述。
    6. 所有描述中第一次涉及所操作物体时请在其之后预留坐标占位符"<x,y>"，例如【白色碗<x,y>】，不用显式写位于什么什么，不需要填入值。
    
    信息如下：
"""


class OAKINK2CLIP(OakInk2Bimanual):
    """
    把 oi2 的整条 sequence，按 program/desc_info 里标的若干段落
    （seg）拆成多个 clip；每个 clip 对应 desc_info 里的一条 seg_desc。
    """

    def __init__(self, cfg, export_packages: bool = False):
        super().__init__(cfg)
        self.extra_root = "/mnt/archive/users/qiuyang/gen_hand/extra"
        self.depth_source = cfg.get("DEPTH_SOURCE", "vggt")
        if self.depth_source not in {"vggt", "metric3d", "da3", "moge"}:
            raise ValueError(
                f"Unsupported DEPTH_SOURCE: {self.depth_source}. "
                "Expected one of {'vggt', 'metric3d', 'da3', 'moge'}."
            )
        self.depth_root = f"/mnt/archive/users/qiuyang/gen_hand/{self.depth_source}/OakInk2"

        self.excluded_cams = ['104422070088']  # 侧边视角遮挡较多

        self.export_packages = export_packages
        self.export_root = os.path.join(
            "/mnt/archive/users/qiuyang/gen_hand/packages",
            "oakink2clip",
            str(self.data_split),
        )
        if self.export_packages:
            os.makedirs(self.export_root, exist_ok=True)

        self.obj_id2name = {}
        self._load_obj_id2name()

        self.light_weight_init = True
        self.light_weight_len = 1
        self.min_motion_frames = 60

        # nvdiffrast context for depth alignment
        self.glctx = dr.RasterizeCudaContext()
        self.align_failed_seqs = []  # record failed alignment seqs

        self._build_cache()

        self._first_frame_mark()
        self._build_annot_info()

    def build_sequence(self):
        """
        手动构建序列数据
        在初始化后，可以修改 self.light_weight_len 等参数，然后调用此方法
        """
        self._build_sequence()

    def __getitem__(self, idx):
        return self.sequences[idx]

    def _load_obj_id2name(self):
        """
        从外部 obj_desc.json 读取物体 id 到名称的映射，用于可视化 / 文本。
        """
        mapping_path = "/mnt/homes/qiuyang-ldap/Documents/HandInfra/data/OakInk-v2/object_raw/obj_desc.json"
        if not os.path.exists(mapping_path):
            print(f"[OAKINK2CLIP] obj_desc mapping not found: {mapping_path}")
            return

        try:
            with open(mapping_path, "r") as f:
                raw = json.load(f)
        except Exception as e:
            print(f"[OAKINK2CLIP] failed to load obj_desc.json: {e}")
            return

        mapping = {}
        for obj_id, info in raw.items():
            # OpenCV putText 对中文支持不好，这里优先使用英文名
            if isinstance(info, dict):
                name = info.get("obj_name") or obj_id
            else:
                name = str(info)
            mapping[obj_id] = name

        self.obj_id2name = mapping

    def _build_cache(self):
        """
        按 (seq_token, cam_name) 聚合帧，然后结合
        - program_extension/endpoint 里 seq_beg / seq_end 的裁剪
        - program/desc_info 里每个 seg 的时间范围

        把整条 seq 切成若干个 clip：
            self.seq_info: list[dict]
                clip_meta = {
                    "seq_idx": 全局 clip 下标,
                    "seq_token": 原始 seq_token,
                    "cam_name": 相机名字(egocentric / allocentric_xxx),
                    "frame_idxs": list[int]，在 self.paired_split_tuple_list 中的 idx
                    "length": 该 clip 的帧数,
                    "seg_key": desc_info 的原始 key 字符串,
                    "seg_desc": 英文描述,
                    "seg_desc_zh": 中文描述,
                }
            self.seq2idxs: dict[int, list[int]]
                key: seq_idx (clip id)
                value: frame_idxs
        """
        self.cache_identifier_dict = {
            "class": "OAKINK2CLIP",
            "data_split": self.data_split,
            "excluded_cams": sorted(list(self.excluded_cams)),
        }
        self.cache_identifier_raw = json.dumps(self.cache_identifier_dict, sort_keys=True)
        self.cache_identifier = hashlib.md5(self.cache_identifier_raw.encode("ascii")).hexdigest()

        self.sequence_cache_identifier = f"{self.cache_identifier}_sequences"
        self.sequence_cache_path = os.path.join("common", "cache", self.name, f"{self.sequence_cache_identifier}.pkl")
        os.makedirs(os.path.dirname(self.sequence_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.sequence_cache_path):
            with open(self.sequence_cache_path, "rb") as f:
                cached_data = pickle.load(f)
                self.seq_info = cached_data["seq_info"]
                self.seq2idxs = cached_data["seq2idxs"]
            return

        # 1) 先按 (seq_token, cam_name) 把所有帧聚合起来
        frames_per_seq = defaultdict(list)  # (seq_token, cam_name) -> [(frame_id, idx), ...]
        seq_range_cache = {}
        endpoint_dir = os.path.join(self.root, "program_extension", "endpoint")

        for frame_idx, info in enumerate(self.paired_split_tuple_list):
            seq_token, cam_name, frame_id = info

            # modify: 增加过滤侧边相机视角的逻辑
            if REV_CAMERA_DEF[cam_name] in self.excluded_cams:
                continue

            # 懒加载 endpoint 裁剪范围（同一个 seq_token 多个相机共用一份）
            if seq_token not in seq_range_cache:
                json_path = os.path.join(endpoint_dir, f"{seq_token}.json")
                if os.path.exists(json_path):
                    try:
                        with open(json_path, "r") as f:
                            meta = json.load(f)
                        seq_beg = meta.get("seq_beg", None)
                        seq_end = meta.get("seq_end", None)
                        if isinstance(seq_beg, int) and isinstance(seq_end, int):
                            seq_range_cache[seq_token] = (seq_beg, seq_end)
                        else:
                            seq_range_cache[seq_token] = None
                    except Exception as e:
                        print(f"[OAKINK2CLIP] failed to load endpoint for {seq_token}: {e}")
                        seq_range_cache[seq_token] = None
                else:
                    seq_range_cache[seq_token] = None

            seq_range = seq_range_cache.get(seq_token, None)
            if seq_range is not None:
                seq_beg, seq_end = seq_range
                # endpoint 里给的是 frame_id 范围，直接过滤
                if frame_id < seq_beg or frame_id > seq_end:
                    continue

            seq_key = (seq_token, cam_name)
            frames_per_seq[seq_key].append((frame_id, frame_idx))

        # 2) 再根据 program/desc_info 里的 seg 信息，把每条 seq 切成多个 clip
        program_root = Path(self.root) / "program"
        desc_dir = program_root / "desc_info"
        program_dir = program_root / "program_info"

        self.seq_info = []
        self.seq2idxs = {}
        clip_idx_counter = 0

        for (seq_token, cam_name), frame_list in frames_per_seq.items():
            if not frame_list:
                continue

            # 先按 frame_id 排个序，方便后面根据时间范围切 clip
            frame_list.sort(key=lambda x: x[0])
            frame_ids = [fid for fid, _ in frame_list]
            seq_beg_avail = frame_ids[0]
            seq_end_avail = frame_ids[-1]

            desc_path = desc_dir / f"{seq_token}.json"
            if desc_path.is_file():
                try:
                    with open(desc_path, "r") as f:
                        segs = json.load(f)
                except Exception as e:
                    print(f"[OAKINK2CLIP] failed to load desc_info {desc_path}: {e}")
                    segs = {}
            else:
                segs = {}

            program_path = program_dir / f"{seq_token}.json"
            if program_path.is_file():
                try:
                    with open(program_path, "r") as f:
                        segs_meta = json.load(f)
                except Exception as e:
                    print(f"[OAKINK2CLIP] failed to load program_info {desc_path}: {e}")
                    segs_meta = {}
            else:
                segs_meta = {}

            if not segs:  # TODO 是不是这里就不需要了？因为oi2本来也会包含整个seq，这里再加就重复了  >> 后来发现不可能都会有segs的
                # dataset_idxs = [idx for _, idx in frame_list]
                # clip_meta = {
                #     "seq_idx": clip_idx_counter,
                #     "seq_token": seq_token,
                #     "cam_name": cam_name,
                #     "frame_idxs": dataset_idxs,
                #     "length": len(dataset_idxs),
                #     "seg_key": None,
                #     "seg_desc": None,
                #     "seg_desc_zh": None,
                # }
                # self.seq_info.append(clip_meta)
                # self.seq2idxs[clip_idx_counter] = dataset_idxs
                # clip_idx_counter += 1
                continue

            # 把 desc_info 里的 key 解析成时间范围：
            # key 形如 "(None, (966, 5954))" 或 "((1059, 6010), (1767, 5962))"
            seg_items = []
            for key_str, seg in segs.items():
                try:
                    lr_interval = ast.literal_eval(key_str)
                except Exception as e:
                    print(f"[OAKINK2CLIP] failed to parse seg key {key_str} "
                          f"for {seq_token}: {e}")
                    continue

                if not isinstance(lr_interval, tuple) or len(lr_interval) != 2:
                    continue

                lh_interval, rh_interval = lr_interval

                has_lh = isinstance(lh_interval, (list, tuple)) and len(lh_interval) == 2
                has_rh = isinstance(rh_interval, (list, tuple)) and len(rh_interval) == 2

                if not has_lh and not has_rh:
                    continue

                # 默认 both；如果只有一只手有区间，就标成 left/right
                handside = "both"
                if has_lh and not has_rh:
                    handside = "left"
                elif has_rh and not has_lh:
                    handside = "right"

                bounds_lo = []
                bounds_hi = []
                # 简单地把两个区间并起来，当作这个 seg 活动的大致时间范围
                for interval in (lh_interval, rh_interval):
                    if isinstance(interval, (list, tuple)) and len(interval) == 2:
                        lo_i, hi_i = int(interval[0]), int(interval[1])
                        bounds_lo.append(lo_i)
                        bounds_hi.append(hi_i)

                if not bounds_lo:
                    continue

                lo = min(bounds_lo)
                hi = max(bounds_hi)

                # 和当前 seq 实际存在的帧做个截断
                lo = max(lo, seq_beg_avail)
                hi = min(hi, seq_end_avail)
                if lo > hi:
                    continue

                anchor = 0.5 * (lo + hi)  # 用来排序的时间中心点
                if key_str in segs_meta.keys():
                    seg_items.append((anchor, lo, hi, key_str, seg, handside, segs_meta[key_str]))
                else:
                    seg_items.append((anchor, lo, hi, key_str, seg, handside, None))

            if not seg_items:
                # # 理论上不会发生，如果 desc_info 解析失败就退化成整条 seq  和之前一样删掉了，因为这里不需要再append一条整的seq
                # dataset_idxs = [idx for _, idx in frame_list]
                # clip_meta = {
                #     "seq_idx": clip_idx_counter,
                #     "seq_token": seq_token,
                #     "cam_name": cam_name,
                #     "frame_idxs": dataset_idxs,
                #     "length": len(dataset_idxs),
                #     "seg_key": None,
                #     "seg_desc": None,
                #     "seg_desc_zh": None,
                # }
                # self.seq_info.append(clip_meta)
                # self.seq2idxs[clip_idx_counter] = dataset_idxs
                # clip_idx_counter += 1
                continue

            # 按时间顺序排序这些 seg
            seg_items.sort(key=lambda x: x[0])

            for _, lo, hi, key_str, seg, handside, seg_meta in seg_items:
                # 找出落在 [lo, hi] 里的所有帧
                clip_pairs = [(frame_id, dataset_idx) for frame_id, dataset_idx in frame_list if lo <= frame_id <= hi]

                if not clip_pairs:
                    # 区间里没有任何帧，跳过
                    continue

                clip_frame_ids = [fid for fid, _ in clip_pairs]
                clip_frame_idxs = [idx for _, idx in clip_pairs]

                clip_meta = {
                    "seq_idx": clip_idx_counter,
                    "seq_token": seq_token,
                    "cam_name": cam_name,
                    "frame_idxs": clip_frame_idxs,
                    "frame_ids": clip_frame_ids,
                    "length": len(clip_frame_idxs),
                    "seg_key": key_str,
                    "seg_desc": seg.get("seg_desc"),
                    "seg_desc_zh": seg.get("seg_desc_zh"),
                    "handside": handside,
                    "prorgam_info": seg_meta
                }
                self.seq_info.append(clip_meta)
                self.seq2idxs[clip_idx_counter] = clip_frame_idxs
                clip_idx_counter += 1

        # 调整每个 clip 的第一帧（在保存缓存之前）
        self._adjust_clips_first_frame(min_ratio=1.0, max_search=100)

        # 写 cache
        if self.use_cache:
            cached_data = {
                "seq_info": self.seq_info,
                "seq2idxs": self.seq2idxs,
            }
            with open(self.sequence_cache_path, "wb") as f:
                pickle.dump(cached_data, f)

    def _adjust_clips_first_frame(self, min_ratio=0.3, max_search=50):
        """
        调整每个 clip 的起始帧，确保第一帧手部可见性满足阈值
        在 _build_cache() 中调用，只在新建缓存时执行

        Args:
            min_ratio: 手部可见性阈值（0-1）
            max_search: 最多往后搜索多少帧
        """
        from .check_first_frame_hand import OAKINK2FirstFrameChecker

        checker = OAKINK2FirstFrameChecker(self)

        print(f"\n{'='*70}")
        print(f"[{self.name}] 调整第一帧手部可见性")
        print(f"{'='*70}")
        print(f"阈值: {min_ratio*100:.0f}%, 最大搜索: {max_search} 帧")

        adjusted_count = 0
        removed_count = 0
        original_clip_count = len(self.seq_info)

        # 调整每个 clip
        new_seq_info = []
        new_seq2idxs = {}
        new_seq_idx_counter = 0  # 重新分配连续的 seq_idx

        for clip_meta in self.seq_info:
            old_seq_idx = clip_meta['seq_idx']
            original_frame_idxs = self.seq2idxs[old_seq_idx]

            # 搜索满足条件的第一帧
            result = checker.find_valid_first_frame(
                old_seq_idx, min_ratio=min_ratio, max_search=max_search
            )

            if result['valid_frame_offset'] is not None:
                start_offset = result['valid_frame_offset']
                if start_offset > 0:
                    adjusted_count += 1

                # 调整 frame_idxs
                new_frame_idxs = original_frame_idxs[start_offset:]
                new_length = len(new_frame_idxs)

                # 更新 clip_meta，重新分配 seq_idx
                new_clip_meta = clip_meta.copy()
                new_clip_meta['seq_idx'] = new_seq_idx_counter  # 重新分配连续的索引
                new_clip_meta['frame_idxs'] = new_frame_idxs
                new_clip_meta['length'] = new_length

                # 如果有 frame_ids，也需要调整
                if 'frame_ids' in clip_meta:
                    new_clip_meta['frame_ids'] = clip_meta['frame_ids'][start_offset:]

                new_seq_info.append(new_clip_meta)
                new_seq2idxs[new_seq_idx_counter] = new_frame_idxs
                new_seq_idx_counter += 1
            else:
                # 没找到有效帧，移除这个 clip
                removed_count += 1

        # 更新数据结构
        self.seq_info = new_seq_info
        self.seq2idxs = new_seq2idxs

        print(f"原始 clips: {original_clip_count}")
        print(f"调整后的 clips: {adjusted_count}")
        print(f"移除的 clips: {removed_count}")
        print(f"保留的 clips: {len(self.seq_info)}")
        print(f"{'='*70}\n")

    def _build_sequence(self):
        """
        有一点不一样的！！这里的左右手操作需要specify
        虽然这里取的是整个clip时间里面的左右手，但是mask是按照seg来定的
        意思是non-valid的不会有填充但是mask有标定
        """
        self.sequences = []
        counter = 0
        align_root = os.path.join("align_vis", self.depth_source, "oakink2clip")
        summary_dir = os.path.join(align_root, "summary")
        detail_dir = os.path.join(align_root, "detail")
        metrics_dir = os.path.join(align_root, "metrics")
        os.makedirs(summary_dir, exist_ok=True)
        os.makedirs(detail_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)
        alignment_metrics_records = []

        for clip_meta in self.seq_info:
            seq_idx = clip_meta["seq_idx"]
            dataset_idxs = self.seq2idxs[seq_idx]
            length = clip_meta["length"]
            seq_token = clip_meta["seq_token"]
            cam_name = clip_meta['cam_name']

            if length < self.min_motion_frames:
                continue

            if self.export_packages:
                save_path = os.path.join(self.export_root, f"seq_{seq_idx}.pt")
                if os.path.exists(save_path):
                    continue

            meta = {
                "dataset_id": "oakink2clip",
                "seq_idx": seq_idx,
                "length": length,
                "handside": clip_meta.get("handside", "both"),
                "is_ego": clip_meta["cam_name"] == "egocentric",
                "seq_token": seq_token,
                "seg_desc": clip_meta.get("seg_desc"),
                "seg_desc_zh": clip_meta.get("seg_desc_zh"),
            }
            mask_info = {
                "valid": True,
                "bbx_xys": True,
                "spv_incam_only": False,
                "has_text": True,
                "has_img_mask": get_valid_mask(length, length),
            }

            # hand_valid_mask: (F, 2) -> [lh, rh] 在该 clip 中这一帧是否处于 seg 指定的时间段内
            hand_valid_mask = torch.zeros(length, 2, dtype=torch.bool)
            seg_key = clip_meta.get("seg_key")
            if seg_key is not None:
                try:
                    lh_interval, rh_interval = ast.literal_eval(seg_key)
                except Exception:
                    lh_interval, rh_interval = None, None

                def in_interval(frame_id, interval):
                    return (isinstance(interval, (list, tuple)) and len(interval) == 2 and
                            int(interval[0]) <= frame_id <= int(interval[1]))

                # 直接用 clip_meta 里缓存的 frame_ids 做向量化判断
                frame_ids = np.asarray(clip_meta.get("frame_ids", []), dtype=np.int32)
                if frame_ids.size == length:
                    if isinstance(lh_interval, (list, tuple)) and len(lh_interval) == 2:
                        lo_lh, hi_lh = int(lh_interval[0]), int(lh_interval[1])
                        lh_mask = (frame_ids >= lo_lh) & (frame_ids <= hi_lh)
                        hand_valid_mask[:, 0] = torch.from_numpy(lh_mask.astype(np.bool_))
                    if isinstance(rh_interval, (list, tuple)) and len(rh_interval) == 2:
                        lo_rh, hi_rh = int(rh_interval[0]), int(rh_interval[1])
                        rh_mask = (frame_ids >= lo_rh) & (frame_ids <= hi_rh)
                        hand_valid_mask[:, 1] = torch.from_numpy(rh_mask.astype(np.bool_))
                else:
                    # 回退到逐帧判断
                    for i, idx in enumerate(dataset_idxs):
                        _, _, frame_id = self.paired_split_tuple_list[idx]
                        if in_interval(frame_id, lh_interval):
                            hand_valid_mask[i, 0] = True  # lh
                        if in_interval(frame_id, rh_interval):
                            hand_valid_mask[i, 1] = True  # rh
            else:
                # 理论上不会发生，保险起见全 True
                hand_valid_mask[:] = True

            # rgb_frames = []
            align_depth_list = []

            F, S = length, 2
            pose_c = torch.empty(F, S, 45, dtype=torch.float32)
            go_c = torch.empty(F, S, 3, dtype=torch.float32)
            shape_c = torch.empty(F, S, 10, dtype=torch.float32)
            transl_c = torch.empty(F, S, 3, dtype=torch.float32)

            pose_w = torch.empty(F, S, 45, dtype=torch.float32)
            go_w = torch.empty(F, S, 3, dtype=torch.float32)
            shape_w = torch.empty(F, S, 10, dtype=torch.float32)
            transl_w = torch.empty(F, S, 3, dtype=torch.float32)

            kp2d = torch.empty(F, S, 21, 2, dtype=torch.float32)
            bbx = torch.empty(F, S, 3, dtype=torch.float32)

            coor_list = []
            T_w2c = torch.empty(F, 4, 4, dtype=torch.float32)
            gravity_vec = torch.tensor([0, -1, 0], dtype=torch.float32)

            cam_intr = self.get_cam_intr(dataset_idxs[0])

            with self.h5_handle as h5f:
                h5_group_lh = f"{seq_token}++{cam_name}++lh"

                # 裁剪h5f的数据
                offsets = []
                for idx in dataset_idxs:
                    _, _, frame_id = self.paired_split_tuple_list[idx]
                    off = self._determine_offset(h5f, h5_group_lh, frame_id)
                    offsets.append(off)
                offsets = np.array(offsets, dtype=np.int64)  # shape (F,)

                # cam_extr 也按 offsets 取
                cam_extr = torch.as_tensor(np.array(h5f[h5_group_lh]["cam_extr"][offsets],
                                                    dtype=np.float32))  # (F, 4, 4)
                T_w2c = cam_extr

                for side_idx, hand_side in enumerate(["lh", "rh"]):
                    if hand_side == 'lh' and clip_meta['handside'] == 'right' or \
                        hand_side == 'rh' and clip_meta['handside'] == 'left':
                        # zero padding
                        pose_c[:, side_idx] = torch.zeros_like(pose_c[:, side_idx])
                        shape_c[:, side_idx] = torch.zeros_like(shape_c[:, side_idx])
                        go_c[:, side_idx] = torch.zeros_like(go_c[:, side_idx])
                        transl_c[:, side_idx] = torch.zeros_like(transl_c[:, side_idx])

                        pose_w[:, side_idx] = torch.zeros_like(pose_w[:, side_idx])
                        shape_w[:, side_idx] = torch.zeros_like(shape_w[:, side_idx])
                        go_w[:, side_idx] = torch.zeros_like(go_w[:, side_idx])
                        transl_w[:, side_idx] = torch.zeros_like(transl_w[:, side_idx])

                        kp2d[:, side_idx] = torch.zeros_like(kp2d[:, side_idx])
                        bbx[:, side_idx] = torch.zeros_like(bbx[:, side_idx])
                        continue

                    h5_group_name = f"{seq_token}++{cam_name}++{hand_side}"

                    raw_hand_pose = np.array(h5f[h5_group_name]["mano_pose"][offsets], dtype=np.float32)
                    raw_hand_pose = torch.as_tensor(raw_hand_pose, dtype=torch.float32)
                    extr_R = cam_extr[..., :3, :3]  # (3, 3)
                    _wrist, _remain = raw_hand_pose[..., 0, :], raw_hand_pose[..., 1:, :]

                    wrist_R = extr_R.matmul(quat_to_rotmat(_wrist))  # (3, 3)
                    wrist = rotmat_to_aa(wrist_R)  # (len, 3)
                    remain = quat_to_aa(_remain)  # (len, 15, 3)
                    remain = remain.reshape(F, -1)
                    pose_c[:, side_idx] = remain
                    go_c[:, side_idx] = wrist
                    pose_w[:, side_idx] = remain
                    go_w[:, side_idx] = torch.as_tensor(quat_to_aa(_wrist), dtype=torch.float32)

                    hand_shape = np.array(h5f[h5_group_name]["mano_shape"][offsets], dtype=np.float32)
                    hand_shape = torch.as_tensor(hand_shape, dtype=torch.float32)  # (len, 10)
                    shape_c[:, side_idx] = hand_shape
                    shape_w[:, side_idx] = hand_shape

                    root_pos_w = np.array(h5f[h5_group_name]['mano_tsl'][offsets], dtype=np.float32)
                    root_pos_w = torch.as_tensor(root_pos_w, dtype=torch.float32)  # (len, 3)

                    # OakInk2 mano_tsl is the wrist/root position. Convert it
                    # to additive MANO translation for the shared renderer.
                    mano_layer = self.lMANO if hand_side == "lh" else self.rMANO
                    theta_w = torch.cat([go_w[:, side_idx], pose_w[:, side_idx]], dim=-1)
                    hand_w = mano_layer(theta_w, shape_w[:, side_idx])
                    root_offset_w = hand_w.joints[:, 0].detach()
                    transl_w[:, side_idx] = root_pos_w - root_offset_w

                    global_orient_c, trans_c = get_c_rootparam(
                        go_w[:, side_idx],
                        transl_w[:, side_idx],
                        T_w2c,
                        torch.zeros(3, dtype=root_pos_w.dtype, device=root_pos_w.device),
                    )
                    go_c[:, side_idx] = global_orient_c
                    transl_c[:, side_idx] = trans_c

                    kp3d = np.array(h5f[h5_group_name]['j'][offsets], dtype=np.float32)
                    kp_np_flat = persp_project(kp3d.reshape(-1, 3), cam_intr)
                    kp_np = kp_np_flat.reshape(F, 21, 2)
                    kp = torch.as_tensor(kp_np, dtype=torch.float32)
                    kp2d[:, side_idx] = kp
                    centers, scales = get_annot_center_scale_seq(kp_np, scale_factor=1.5)
                    bbx[:, side_idx] = torch.tensor(np.stack([centers[:, 0], centers[:, 1], scales], axis=-1),
                                                    dtype=torch.float32)
            
            first_img = torch.as_tensor(self.get_image(dataset_idxs[0]), dtype=torch.uint8)
            # for idx in dataset_idxs:
            #     img = self.get_image(idx)
            #     rgb_frames.append(torch.as_tensor(img, dtype=torch.uint8))
                # align_depth = self.get_align_depth(idx)
                # align_depth_list.append(torch.as_tensor(align_depth, dtype=torch.float32))

            normed_T_w2c = normalize_T_w2c(T_w2c)
            cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])
            cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])  # (F, 3)
            R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)
            """
            xy 和 text TODO
            """
            for key in self.points[seq_idx]:
                for obj_id, xy in self.points[seq_idx][key].items():
                    coor_list.append({"obj": self.obj_id2name[obj_id], "xy": xy})

            # text = self.text[seq_idx]

            # imgseq = torch.stack(rgb_frames)
            cam_intr = torch.as_tensor(cam_intr, dtype=torch.float32)

            """
            ===对齐深度===
            """
            ff_idx = dataset_idxs[0]

            depth_source = self.depth_source
            if depth_source == "vggt":
                ff_metric_depth = self.get_align_depth(ff_idx)
            else:
                ff_metric_depth = self.get_depth(ff_idx)

            if ff_metric_depth is None:
                self.align_failed_seqs.append({
                    "seq_idx": seq_idx,
                    "error": "metric_depth is None",
                })
                print(f"[OAKINK2CLIP] Skipping seq {seq_idx}: metric_depth is None")
                continue
            try:
                ff_metric_depth_np, ff_xyz_map_np = prepare_alignment_depth(ff_metric_depth, depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({
                    "seq_idx": seq_idx,
                    "error": str(e),
                })
                print(f"[OAKINK2CLIP] Skipping seq {seq_idx}: {e}")
                continue
            ff_metric_depth = torch.as_tensor(ff_metric_depth_np, dtype=torch.float32)

            ff_hand_verts_raw = self.get_verts_3d(ff_idx)  # (2, N, 3) for left/right hand
            ff_hand_faces_raw = self.get_hand_faces(ff_idx)  # (2, M, 3) for left/right hand

            # 展平手数据
            num_verts_per_hand = ff_hand_verts_raw.shape[1]
            ff_hand_verts = ff_hand_verts_raw.reshape(-1, 3)  # (2*N, 3)
            # Adjust face indices
            ff_hand_faces = np.concatenate([
                ff_hand_faces_raw[0],  # left hand faces
                ff_hand_faces_raw[1] + num_verts_per_hand,  # right hand faces with offset
            ], axis=0)

            ff_obj_verts_raw = self.get_obj_verts_3d(ff_idx)  # tuple: ((lh_objs...), (rh_objs...))
            ff_obj_faces_raw = self.get_obj_faces(ff_idx)  # tuple: ((lh_faces...), (rh_faces...))

            def flatten_obj_data(data_tuple):
                """Flatten ((lh_data...), (rh_data...)) into a single list of arrays"""
                result = []
                for side_data in data_tuple:
                    if side_data is not None:
                        for arr in side_data:
                            if arr is not None:
                                result.append(arr)
                return result

            ff_obj_verts_list = flatten_obj_data(ff_obj_verts_raw)
            ff_obj_faces_list = flatten_obj_data(ff_obj_faces_raw)

            # Concatenate verts, adjust faces indices
            if ff_obj_verts_list:
                ff_obj_verts = np.concatenate(ff_obj_verts_list, axis=0)
                # Adjust face indices 
                ff_obj_faces_adjusted = []
                vert_offset = 0
                for verts, faces in zip(ff_obj_verts_list, ff_obj_faces_list):
                    ff_obj_faces_adjusted.append(faces + vert_offset)
                    vert_offset += len(verts)
                ff_obj_faces = np.concatenate(ff_obj_faces_adjusted, axis=0)
            else:
                ff_obj_verts = None
                ff_obj_faces = None

            ff_camera_intr = cam_intr.numpy()
            H, W = ff_metric_depth.shape

            # Scale intrinsics if depth resolution differs from original image size
            orig_w, orig_h = self.get_raw_img_size(ff_idx)
            if W != orig_w or H != orig_h:
                scale_x = W / orig_w
                scale_y = H / orig_h
                ff_camera_intr = ff_camera_intr.copy()
                ff_camera_intr[0, 0] *= scale_x  # fx
                ff_camera_intr[1, 1] *= scale_y  # fy
                ff_camera_intr[0, 2] *= scale_x  # cx
                ff_camera_intr[1, 2] *= scale_y  # cy
                print(f"[OAKINK2CLIP] Scaled intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")

            align_result = align_depth_to_mesh(
                metric_depth=ff_metric_depth.numpy(),
                hand_verts=ff_hand_verts,
                hand_faces=ff_hand_faces,
                obj_verts=ff_obj_verts,
                obj_faces=ff_obj_faces,
                K=ff_camera_intr,
                H=H,
                W=W,
                glctx=self.glctx,
                verbose=False,
            )
            

            if not self.export_packages:  # 可视化深度对齐
                from .align_utils import visualize_alignment, visualize_depth_detail

                visualize_alignment(
                    metric_depth=ff_metric_depth.numpy(),
                    aligned_depth=align_result["aligned_depth"],
                    rendered_depth=align_result["rendered_depth"],
                    scale=align_result["scale"],
                    save_path=os.path.join(summary_dir, f"seq_{seq_idx}.png"),
                    show=False,
                )
                # 单独可视化对齐后的深度图
                visualize_depth_detail(
                    align_result["aligned_depth"],
                    title=f"OAKINK2CLIP seq_{seq_idx} Aligned Depth",
                    save_path=os.path.join(detail_dir, f"seq_{seq_idx}_aligned.png"),
                    show=False,
                )
                alignment_metrics = dict(align_result.get("metrics", {}))
                alignment_metrics.update({
                    "dataset": "oakink2clip",
                    "depth_source": depth_source,
                    "seq_idx": int(seq_idx),
                    "sequence_key": f"{seq_token}|{cam_name}|{clip_meta.get('seg_key')}",
                    "success": bool(align_result["success"]),
                    "error": align_result["error"],
                    "scale": float(align_result["scale"]),
                })
                alignment_metrics_records.append(alignment_metrics)
                save_metrics_json(
                    alignment_metrics,
                    os.path.join(metrics_dir, f"seq_{seq_idx}.json"),
                )

            if not align_result["success"]:
                self.align_failed_seqs.append({
                    "seq_idx": seq_idx,
                    "error": align_result["error"],
                })
                print(f"[OAKINK2CLIP] Alignment failed for seq {seq_idx}: {align_result['error']}")
                continue  # skip this seq

            xyz_map = build_aligned_xyz_map(
                aligned_depth=align_result["aligned_depth"],
                cam_intr=cam_intr,
                depth_source=depth_source,
                source_xyz_map=ff_xyz_map_np,
                scale=align_result["scale"],
            )
            """
            组装每个sequence的info
            """
            mano_params_c = {
                "pose": pose_c,  # (F, 2, 45)
                "shape": shape_c,  # (F, 2, 10)
                "global_orient": go_c,  # (F, 2, 3)
                "transl": transl_c,  # (F, 2, 3)
            }
            mano_params_w = {
                "pose": pose_w,  # (F, 2, 45)
                "shape": shape_w,  # (F, 2, 10)
                "global_orient": go_w,  # (F, 2, 3)
                "transl": transl_w,  # (F, 2, 3)
            }
            mask_info['hand_valid_mask'] = hand_valid_mask
            seq_info = {
                'meta': meta,
                'length': length,
                'mano_params_c': mano_params_c,
                'mano_params_w': mano_params_w,
                'R_c2gv': R_c2gv,
                'gravity_vec': gravity_vec,
                'bbx_xys': bbx,
                'K_fullimg': cam_intr,
                'first_img': first_img,
                "xyzmap": xyz_map,
                # "alignment_metrics": alignment_metrics,
                'kp2d': kp2d,
                'cam_angvel': cam_angvel,
                'cam_tvel': cam_tvel,
                'T_w2c': normed_T_w2c,
                'mask': mask_info,
            }
            counter += 1
            print(f"oi2clip: {counter}")

            if self.export_packages:
                os.makedirs(self.export_root, exist_ok=True)
                save_path = os.path.join(self.export_root, f"seq_{seq_idx}.pt")
                torch.save(seq_info, save_path)

            if self.light_weight_init:
                self.sequences.append(seq_info)
                if len(self.sequences) >= self.light_weight_len:
                    break
        
        failed_path = os.path.join("common", "cache", self.name, "align_failed_oakink2clip.json")
        # Save failed alignment seqs to JSON
        if self.align_failed_seqs:
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            with open(failed_path, "w") as f:
                json.dump(self.align_failed_seqs, f, indent=2)

        if not self.export_packages:
            save_metrics_csv(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.csv"))
            save_metrics_json(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.json"))
            print(f"[OAKINK2CLIP] Saved {len(self.align_failed_seqs)} failed alignments to {failed_path}")

    def _first_frame_mark(self):
        """
        对每个 clip 的 seq_idx：
        - 用 obj_list_{lh,rh}_data / indices 扫整条 seq_token+cam_name，收集这一条 seq 下
          左/右手所有出现过的 obj_id（并集）
        - 再用「该 clip 第一帧 frame_id 对应的 offset」去取每个 obj_id 在这一帧的
          obj_transf_cam[offset_first]（canon -> cam）
        - 投影到 2D，得到这个物体在该 clip 第一帧上的位置

        最终:
            self.points[seq_idx] = {
                "lh": {obj_id: tensor([u, v])},
                "rh": {obj_id: tensor([u, v])},
            }
        """
        self.points_cache_idtf = f"{self.cache_identifier}_points"
        self.points_cache_path = os.path.join("common", "cache", self.name, f"{self.points_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.points_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.points_cache_path):
            with open(self.points_cache_path, "rb") as f:
                tmp = pickle.load(f)
                self.points = tmp["points"]
            return

        points = {}

        with self.h5_obj_handle as h5f:
            for clip_meta in self.seq_info:
                seq_idx = clip_meta["seq_idx"]
                seq_token = clip_meta["seq_token"]
                cam_name = clip_meta["cam_name"]
                dataset_idxs = self.seq2idxs[seq_idx]

                if not dataset_idxs:
                    continue

                idx0 = dataset_idxs[0]
                _, _, frame_id0 = self.paired_split_tuple_list[idx0]

                h5_group_name = f"{seq_token}++{cam_name}"

                try:
                    offset_first = self._determine_offset(h5f, h5_group_name, frame_id0)
                except Exception as e:
                    print(f"[OAKINK2CLIP._first_frame_mark] failed to determine offset "
                          f"for {h5_group_name}, frame_id={frame_id0}: {e}")
                    continue

                cam_intr = self.get_cam_intr(idx0)
                obj_transf_group = h5f[h5_group_name]["obj_transf_map_cam"]

                seq_points = {"lh": {}, "rh": {}}

                for hand_side in ["lh", "rh"]:
                    data_ds = h5f[h5_group_name][f"obj_list_{hand_side}_data"]
                    idx_ds = h5f[h5_group_name][f"obj_list_{hand_side}_indices"]

                    data = data_ds[:]  # 所有帧的 obj_id 串在一起
                    indices = idx_ds[:]  # 长度 = num_frames + 1

                    if data.size == 0:
                        continue

                    # 解码成字符串列表
                    data_dec = [s.decode("utf-8") if isinstance(s, (bytes, np.bytes_)) else str(s) for s in data]

                    if clip_meta['prorgam_info'] != None:
                        obj_ids_all = clip_meta['prorgam_info'][f'obj_list_{hand_side}'] # 改成直接从json里面取了
                    else:
                        obj_ids_all = set()
                        for idx in dataset_idxs:  # 有点麻烦 只取这个clip里面涉及到的物体
                            _, _, frame_id = self.paired_split_tuple_list[idx]
                            try:
                                offset = self._determine_offset(h5f, h5_group_name, frame_id)
                            except Exception:
                                continue
                            start = int(indices[offset])
                            end = int(indices[offset + 1])
                            for obj_id in data_dec[start:end]:
                                obj_ids_all.add(obj_id)
                    if obj_ids_all == None:
                        continue

                    valid_ids = []  # 有 pose 且落在图像内部
                    outside_ids = []  # 有 pose 但投影到图像外
                    skipped_no_group = []  # 没有 obj_transf_cam entry
                    skipped_short_traj = []  # 轨迹太短，offset 超界

                    first_frame_path = self.get_image_path(idx0)
                    img = cv2.imread(first_frame_path)
                    if img is not None:
                        h, w = img.shape[:2]
                    else:
                        h, w = None, None

                    # 对所有 obj_id，都用“clip 第一帧 offset_first”取位姿
                    for obj_id in obj_ids_all:
                        if obj_id not in obj_transf_group:
                            skipped_no_group.append(obj_id)
                            continue

                        transf_seq = np.array(
                            obj_transf_group[obj_id]["obj_transf_cam"][:],
                            dtype=np.float32,
                        )  # (T, 4, 4)
                        if offset_first >= transf_seq.shape[0]:
                            skipped_short_traj.append(obj_id)
                            continue

                        T_obj = transf_seq[offset_first]

                        try:  # 使用 canonical mesh 的几何中心
                            mesh = None
                            if getattr(self, "mesh_store", None) is not None and obj_id in self.mesh_store:
                                mesh = self.mesh_store[obj_id]
                            else:
                                mesh = self._try_load_obj(obj_id)
                                if getattr(self, "mesh_store", None) is not None:
                                    self.mesh_store[obj_id] = mesh

                            bounds = np.asarray(mesh.bounds, dtype=np.float32)  # (2, 3)
                            center_can = bounds.mean(axis=0)  # (3,)

                            R_obj = T_obj[:3, :3]  # (3, 3)
                            t_obj = T_obj[:3, 3]  # (3,)
                            center_cam = (R_obj @ center_can + t_obj)[None, :]  # (1, 3)
                        except Exception as e:
                            print(f"[OAKINK2CLIP._first_frame_mark] use origin for obj_id={obj_id} "
                                  f"due to: {e}")
                            center_cam = T_obj[:3, 3][None, :]  # (1, 3)

                        center_uv = persp_project(center_cam, cam_intr)[0].astype(np.float32)  # (2,)
                        u, v = float(center_uv[0]), float(center_uv[1])

                        if h is not None and w is not None and 0 <= u < w and 0 <= v < h:
                        # if h is not None and w is not None:
                            center_uv_ratio = center_uv / np.array([w, h])
                            seq_points[hand_side][obj_id] = torch.as_tensor(center_uv_ratio, dtype=torch.float32)
                            valid_ids.append(obj_id)
                        else:
                            outside_ids.append(obj_id) # 暂时修改了这里因为obj需要完整的，虽然图像上可能看不到？先试试

                    # debug 打印留着占位，和 OAKINK2 保持一致
                    all_ids_sorted = sorted(obj_ids_all)
                    valid_ids_sorted = sorted(valid_ids)
                    nonvalid_ids_sorted = sorted(set(obj_ids_all) - set(valid_ids))

                    if False:
                        print(f"[debug][OAKINK2CLIP._first_frame_mark] seq_idx={seq_idx}, hand_side={hand_side}")
                        print(f"  all obj_ids: {all_ids_sorted}")
                        print(f"  valid obj_ids (pose & inside image): {valid_ids_sorted}")
                        print(f"  non-valid obj_ids (others): {nonvalid_ids_sorted}")
                        print(f"    - skipped (no obj_transf_cam entry): {sorted(skipped_no_group)}")
                        print(f"    - skipped (traj shorter than offset_first): {sorted(skipped_short_traj)}")
                        print(f"    - have pose but outside image: {sorted(outside_ids)}")

                        for obj_id in valid_ids:
                            uv = seq_points[hand_side][obj_id]
                            u, v = float(uv[0]), float(uv[1])

                            # 名字：有 obj_id2name 就用 name，没有就用 id
                            if hasattr(self, "obj_id2name"):
                                obj_name = self.obj_id2name.get(obj_id, obj_id)
                            else:
                                obj_name = obj_id

                            if 0 <= u < w and 0 <= v < h:
                                x, y = int(round(u)), int(round(v))
                                color = (0, 255, 0) if hand_side == "lh" else (255, 0, 0)

                                cv2.circle(img, (x, y), 6, color, -1)
                                cv2.putText(
                                    img,
                                    str(obj_name),
                                    (x + 5, y - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4,
                                    color,
                                    1,
                                    cv2.LINE_AA,
                                )

                                scale = 1
                                img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
                                win_name = f"oakink2clip_first_frame_objs_{seq_idx}_{hand_side}"
                                cv2.imshow(win_name, img_small)
                                cv2.waitKey(0)
                                cv2.destroyWindow(win_name)

                points[seq_idx] = seq_points

        self.points = points

        if self.use_cache:
            with open(self.points_cache_path, "wb") as f:
                pickle.dump({"points": self.points}, f)

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict:
        """
        计算指定帧的左右手 bounding box
        返回: {"lh": [x1, y1, x2, y2], "rh": [x1, y1, x2, y2]} (像素坐标)
        """
        seq_token, cam_name, frame_id = self.paired_split_tuple_list[dataset_idx]
        cam_intr = self.get_cam_intr(dataset_idx)

        result = {"lh": None, "rh": None}

        with self.h5_handle as h5f:
            h5_group_lh = f"{seq_token}++{cam_name}++lh"
            offset = self._determine_offset(h5f, h5_group_lh, frame_id)

            for hand_side in ["lh", "rh"]:
                h5_group_name = f"{seq_token}++{cam_name}++{hand_side}"
                try:
                    kp3d = np.array(h5f[h5_group_name]['j'][offset], dtype=np.float32)
                    kp2d = persp_project(kp3d, cam_intr)

                    x_min, y_min = kp2d.min(axis=0)
                    x_max, y_max = kp2d.max(axis=0)

                    pad = 20
                    result[hand_side] = [
                        float(x_min - pad), float(y_min - pad),
                        float(x_max + pad), float(y_max + pad)
                    ]
                except Exception:
                    result[hand_side] = None

        return result

    def _build_annot_info(self):
        """
        保存每个 clip 的基础标注信息到 json：
        points, handside, seg_desc, first_frame_path 等
        """
        dataset_name = type(self).__name__.lower()
        annot_info_dir = os.path.join("annot_frames_info", str(self.data_split))
        os.makedirs(annot_info_dir, exist_ok=True)
        self.annot_info_path = os.path.join(annot_info_dir, f"{dataset_name}.json")

        # 缓存：若已存在则直接加载
        if os.path.exists(self.annot_info_path):
            with open(self.annot_info_path, "r") as f:
                self.annot_info = json.load(f)
            return

        annot_info = {}

        for clip_meta in self.seq_info:
            seq_idx = clip_meta["seq_idx"]
            seq_token = clip_meta["seq_token"]
            handside = clip_meta.get("handside", "both")
            seg_desc = clip_meta.get("seg_desc")
            seg_desc_zh = clip_meta.get("seg_desc_zh")

            dataset_idxs = self.seq2idxs.get(seq_idx, [])
            if not dataset_idxs:
                continue

            # idx_mid = (dataset_idxs[0] + dataset_idxs[-1]) // 2
            # mid_frame_path = self.get_image_path(idx_mid)
            max_frames = 8
            selected_idxs = np.linspace(dataset_idxs[0], dataset_idxs[-1] + 1, max_frames, dtype=int) # 抽取的下标(在数据集scale)
            frame_paths = [str(self.get_image_path(i)) for i in selected_idxs]

            seq_points = self.points.get(seq_idx, {"lh": {}, "rh": {}})

            def _collect_points(side_key):
                res = []
                side_dict = seq_points.get(side_key, {})
                for obj_id, xy in side_dict.items():
                    if hasattr(self, "obj_id2name"):
                        obj_name = self.obj_id2name.get(obj_id, obj_id)
                    else:
                        obj_name = obj_id
                    ratio = xy.tolist() if hasattr(xy, "tolist") else [float(xy[0]), float(xy[1])]
                    res.append({"obj_name": obj_name, "ratio": ratio})
                return res

            lh_points = _collect_points("lh")
            rh_points = _collect_points("rh")

            annot_info[seq_idx] = {
                "seq_token": seq_token,
                "handside": handside,
                "points": {
                    "lh": lh_points,
                    "rh": rh_points,
                },
                "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                "seg_desc": seg_desc,
                "seg_desc_zh": seg_desc_zh,
                "frame_paths": frame_paths,
            }

        self.annot_info = annot_info
        with open(self.annot_info_path, "w") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def _load_program_text_mapping(self):
        """
        读取 OakInk-v2/program 下的 task_target、desc_info、initial_condition_info，
        按 seq_token 组织成一个字典，只在初始化时加载一次。

        返回:
            dict:
                {
                    seq_token: {
                        "task_target": str 或 None,
                        "desc": [str, ...],          # 英文分段描述
                        "desc_zh": [str, ...],       # 中文分段描述
                        "initial_condition": [str, ...],
                        "recipe": [str, ...],
                    },
                    ...
                }
        """

        program_root = Path(os.path.join(self.root, "program"))
        if not program_root.exists():
            print(f"[OAKINK2CLIP] program directory not found: {program_root}")
            return {}

        mapping = defaultdict(lambda: {
            "task_target": None,
            "desc": [],
            "desc_zh": [],
            "initial_condition": [],
            "recipe": [],
        })

        # 1) task_target.json: 高层任务描述，key 形如 scene_01__A001/seq__... → 统一成 scene_01__A001++seq__...
        task_path = program_root / "task_target.json"
        if task_path.is_file():
            try:
                with open(task_path, "r") as f:
                    raw_task = json.load(f)
                for k, v in raw_task.items():
                    seq_token = k.replace("/", "++", 1)
                    mapping[seq_token]["task_target"] = v
            except Exception as e:
                print(f"[OAKINK2CLIP] failed to load task_target.json: {e}")

        # 2) desc_info: 分段动作描述（中英文）
        desc_dir = program_root / "desc_info"
        if desc_dir.is_dir():
            for fp in desc_dir.glob("*.json"):
                seq_token = fp.stem  # 形如 scene_01__A001++seq__...
                try:
                    with open(fp, "r") as f:
                        segs = json.load(f)
                except Exception as e:
                    print(f"[OAKINK2CLIP] failed to load desc_info {fp}: {e}")
                    continue

                for seg in segs.values():
                    en = seg.get("seg_desc")
                    zh = seg.get("seg_desc_zh")
                    if en is not None:
                        mapping[seq_token]["desc"].append(en)
                    if zh is not None:
                        mapping[seq_token]["desc_zh"].append(zh)

        # 3) initial_condition_info: initial_condition + recipe
        init_dir = program_root / "initial_condition_info"
        if init_dir.is_dir():
            for fp in init_dir.glob("*.json"):
                seq_token = fp.stem
                try:
                    with open(fp, "r") as f:
                        info = json.load(f)
                except Exception as e:
                    print(f"[OAKINK2CLIP] failed to load initial_condition_info {fp}: {e}")
                    continue

                init_list = info.get("initial_condition", [])
                recipe_list = info.get("recipe", [])
                # 保证是 list[str]
                if isinstance(init_list, list):
                    mapping[seq_token]["initial_condition"] = init_list
                if isinstance(recipe_list, list):
                    mapping[seq_token]["recipe"] = recipe_list

        return dict(mapping)

    def _annotate_text(self):
        """
        因为已经是clip level的序列了，所以只有low level的能用（？
        TODO 加上操作手
        """
        self.text_cache_idtf = f"{self.cache_identifier}_text"
        self.text_cache_path = os.path.join("common", "cache", self.name, f"{self.text_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.text_cache_path), exist_ok=True)

        if os.path.exists(self.text_cache_path):
            with open(self.text_cache_path, "rb") as f:
                self.text = pickle.load(f)
            return

        self.text = {}

        for clip_meta in self.seq_info:
            seq_id = clip_meta["seq_idx"]
            hand_side = "both"
            seq_token = clip_meta["seq_token"]
            dataset_idxs = self.seq2idxs[seq_id]
            if not dataset_idxs:
                continue

            idx0 = dataset_idxs[0]

            # 物体及坐标描述
            tmp = []
            for key in self.points[seq_id]:
                for obj_id, xy in self.points[seq_id][key].items():
                    obj_name = self.obj_id2name.get(obj_id, obj_id)
                    tmp.append({"obj": obj_name, "xy": xy})

            obj_desc = "; ".join(f"{item['obj']}({item['xy'][0]},{item['xy'][1]})" for item in tmp)

            first_frame_path = self.get_image_path(idx0)
            image_uri = "file://" + quote(first_frame_path, safe="/._-")

            # low：该 clip 对应的 seg 描述
            seg_desc = clip_meta.get("seg_desc")
            if seg_desc is not None:
                low_prompt = (f"操作的物体及坐标: {obj_desc}\n"
                              f"操作手:{hand_side}\n"
                              f"操作步骤: {seg_desc}")
                print(low_prompt)
                low_messages = [
                    {
                        "role": "system",
                        "content": low_system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "text": low_prompt
                            },
                            {
                                "image": image_uri
                            },
                        ],
                    },
                ]

                low_response = dashscope.MultiModalConversation.call(
                    api_key="sk-8d2bf07f303d44799209388a5122d38a",
                    model="qwen3-vl-32b-instruct",
                    messages=low_messages,
                    result_format="message",
                )
                low_text = low_response["output"]["choices"][0]["message"]["content"][0]["text"]
                print(low_text)
                self.text[seq_id] = low_text
            else:
                self.text[seq_id]["low_level"] = None

        with open(self.text_cache_path, "wb") as f:
            pickle.dump(self.text, f)
    
    def get_depth(self, idx):
        seq_token, cam_name, frame_id = self.paired_split_tuple_list[idx]

        cam_serial = REV_CAMERA_DEF[cam_name]

        depth_path = os.path.join(
            self.depth_root,
            seq_token,  # 目录名：scene_01__A001++seq__... 这一串
            cam_serial,  # 目录名：104422070088 之类
            f"{frame_id:06d}.npy",
        )

        if not os.path.exists(depth_path):
            print(f"[OAKINK2CLIP.get_depth] depth file not found: {depth_path}")
            return None

        depth = np.load(depth_path).astype(np.float32)
        return depth

    def get_align_depth(self, idx, use_inverse=False):
        """
        读取用 VGGT 跑出来的对齐 depth（和 OAKINK2 一致）
        返回:
            np.ndarray: (H, W), float32
            use_inverse: 如果VGGT输出的是disparity，设为True取倒数
        """
        seq_token, cam_name, frame_id = self.paired_split_tuple_list[idx]

        depth_root = os.path.join(self.extra_root, "OakInk2", "depth_real")
        cam_serial = REV_CAMERA_DEF[cam_name]

        depth_path = os.path.join(
            depth_root,
            seq_token,  # 目录名：scene_01__A001++seq__... 这一串
            cam_serial,  # 目录名：104422070088 之类
            f"{frame_id:06d}.npy",
        )

        if not os.path.exists(depth_path):
            print(f"[OAKINK2CLIP.get_align_depth] depth file not found: {depth_path}")
            return None

        depth = np.load(depth_path).astype(np.float32)

        # 如果是disparity，取倒数转成depth
        if use_inverse:
            depth = 1.0 / np.clip(depth, 1e-6, None)

        # Resize to original image size if needed
        target_w, target_h = self.get_raw_img_size(idx)  # (W, H)
        if depth.shape != (target_h, target_w):
            import cv2
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return depth
