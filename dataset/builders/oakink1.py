import os
import pickle
import json
import hashlib
from collections import defaultdict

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

from third_party.HandInfra.lib.datasets.oakink import OakInk

system_prompt = """
    你是一个视觉文本标记大师。我希望你能够根据我提供的每一份信息，输出一句文字描述。
    以下是对该任务的具体描述：
    我会给你一张初始状态的图片，右手操作的物体名称以及物体在图片中的位置. 以及一个接下来要进行的操作动词，包括use、liftup和hold。 操作只发生在给出的物体之间。
    你需要输出一段合理流畅的人手对该段操作的文字描述.
    其中物体的名字之后可能带有数字，请忽略；如果是use的话，请根据物体名字和外观给出合适的描述。 
    
    要求：
    1. 对序列的描述不得漏掉任何信息。!!不可输出任何其他内容!!, 保持在100字以内。
    2. 文字描述中一旦涉及到某具体物体时, 需要通过阅读图片对该物体做出详细的外观描述。
    3. 不得加入任何未知信息，所有的描述必须带有精确信息，例如"一个位置"这样模糊的词不能要。
    4. 不得加入任何你的主观评价和推测，只需要对手操作物体的这个过程进行描述即可。
    5. 不需要任何关于操作者的描述。
    6. 所有描述中第一次涉及所操作物体时请在其之后预留坐标占位符"<x,y>"，例如【白色碗<x,y>】，不用显式写位于什么什么，不需要填入值。
    
    信息如下：
"""

INTENT_MAPPING = {
    "0001": "use",
    "0002": "hold",
    "0003": "liftup",
}


class OAKINK1(OakInk):
    """
    只用一只手的，不要handover
    """

    def __init__(self, cfg, export_packages: bool = False):
        super().__init__(cfg)

        obj_meta_path = os.path.join(self.data_root, "OakInk", "shape", "metaV2", "object_id.json")
        with open(obj_meta_path, "r") as f:
            self.obj_id2name = json.load(f)

        self.extra_root = "/mnt/archive/users/qiuyang/gen_hand/extra"
        self.depth_source = cfg.get("DEPTH_SOURCE", "vggt")
        if self.depth_source not in {"vggt", "metric3d", "da3", "moge"}:
            raise ValueError(
                f"Unsupported DEPTH_SOURCE: {self.depth_source}. "
                "Expected one of {'vggt', 'metric3d', 'da3', 'moge'}."
            )
        self.depth_root = f"/mnt/archive/users/qiuyang/gen_hand/{self.depth_source}/OakInk"

        self.export_packages = export_packages
        self.export_root = os.path.join(
            "/mnt/archive/users/qiuyang/gen_hand/packages",
            "oakink1",
            str(self.data_split),
        )
        if self.export_packages:
            os.makedirs(self.export_root, exist_ok=True)
        self.use_cache = True
        self.light_weight_init = True
        self.light_weight_len = 1
        self.min_motion_frames = 60

        # nvdiffrast context for depth alignment
        self.glctx = dr.RasterizeCudaContext()
        self.align_failed_seqs = []  # record failed alignment seqs

        self._build_cache()

        self._first_frame_mark()
        self._build_annot_info()
        # self._annotate_text()
        # 注意：不再自动调用 _build_sequence()
        # 用户需要手动调用 dataset.build_sequence() 来构建序列数据

    def build_sequence(self):
        """
        手动构建序列数据
        在初始化后，可以修改 self.light_weight_len 等参数，然后调用此方法
        """
        self._build_sequence()

    def __getitem__(self, idx):
        return self.sequences[idx]

    def _build_cache(self):
        """
        self.info_list
        """

        self.cache_identifier_dict = {
            "class": "OakInk1",  # To avoid conflict with the original TACO cache
            "data_split": self.data_split,
        }
        self.cache_identifier_raw = json.dumps(self.cache_identifier_dict, sort_keys=True)
        self.cache_identifier = hashlib.md5(self.cache_identifier_raw.encode("ascii")).hexdigest()

        self.sequence_cache_identifier = f"{self.cache_identifier}_sequences"
        self.sequence_cache_path = os.path.join("common", "cache", self.name, f"{self.sequence_cache_identifier}.pkl")

        os.makedirs(os.path.dirname(self.sequence_cache_path), exist_ok=True)

        # Try to load from cache
        if self.use_cache and os.path.exists(self.sequence_cache_path):
            with open(self.sequence_cache_path, "rb") as f:
                cached_data = pickle.load(f)
                self.seq_info = cached_data["seq_info"]
                self.seq2idxs = cached_data["seq2idxs"]
            return

        frames_per_seq = defaultdict(list)

        for frame_idx, info in enumerate(self.info_list):
            pk, sid, fid, vid = info
            seq_key = (pk, sid, vid)
            frames_per_seq[seq_key].append((fid, frame_idx))

        self.seq_info = []
        self.seq2idxs = {}
        seq_idx_counter = 0

        for (pk, sid, vid), frame_list in frames_per_seq.items():
            frame_list.sort(key=lambda x: x[0])
            dataset_idxs = [x[1] for x in frame_list]

            seq_meta = {
                "seq_idx": seq_idx_counter,
                "pk": pk,  # 某路径前缀
                "sid": sid,  # session id
                "cam_id": vid,  # camera id，包括northeast之类
                "frame_idxs": dataset_idxs,
                "length": len(dataset_idxs),
            }
            self.seq_info.append(seq_meta)
            self.seq2idxs[seq_idx_counter] = dataset_idxs
            seq_idx_counter += 1

        self._adjust_seqs_first_frame(min_ratio=1.0, max_search=50)

        if self.use_cache:
            cached_data = {"seq_info": self.seq_info, "seq2idxs": self.seq2idxs}
            with open(self.sequence_cache_path, "wb") as f:
                pickle.dump(cached_data, f)

    def _adjust_seqs_first_frame(self, min_ratio=0.3, max_search=50):
        """
        调整每个序列的起始帧，确保第一帧手部可见性满足阈值
        在 _build_cache() 中调用，只在新建缓存时执行

        Args:
            min_ratio: 手部可见性阈值（0-1）
            max_search: 最多往后搜索多少帧
        """
        from .check_first_frame_hand import OAKINK1FirstFrameChecker

        checker = OAKINK1FirstFrameChecker(self)

        print(f"\n{'='*70}")
        print(f"[{self.name}] 调整第一帧手部可见性")
        print(f"{'='*70}")
        print(f"阈值: {min_ratio*100:.0f}%, 最大搜索: {max_search} 帧")

        adjusted_count = 0
        removed_count = 0
        original_seq_count = len(self.seq_info)

        # 调整每个序列
        new_seq_info = []
        new_seq2idxs = {}
        new_seq_idx_counter = 0  # 重新分配连续的 seq_idx

        for seq_meta in self.seq_info:
            old_seq_idx = seq_meta['seq_idx']
            original_dataset_idxs = self.seq2idxs[old_seq_idx]

            # 搜索满足条件的第一帧
            result = checker.find_valid_first_frame(
                old_seq_idx, min_ratio=min_ratio, max_search=max_search
            )

            if result['valid_frame_offset'] is not None:
                start_offset = result['valid_frame_offset']
                if start_offset > 0:
                    adjusted_count += 1

                # 调整 dataset_idxs
                new_dataset_idxs = original_dataset_idxs[start_offset:]
                new_length = len(new_dataset_idxs)

                # 更新 seq_meta，重新分配 seq_idx
                new_seq_meta = seq_meta.copy()
                new_seq_meta['seq_idx'] = new_seq_idx_counter  # 重新分配连续的索引
                new_seq_meta['length'] = new_length

                new_seq_info.append(new_seq_meta)
                new_seq2idxs[new_seq_idx_counter] = new_dataset_idxs
                new_seq_idx_counter += 1
            else:
                # 没找到有效帧，移除这个序列
                removed_count += 1

        # 更新数据结构
        self.seq_info = new_seq_info
        self.seq2idxs = new_seq2idxs

        print(f"原始序列: {original_seq_count}")
        print(f"调整后的序列: {adjusted_count}")
        print(f"移除的序列: {removed_count}")
        print(f"保留的序列: {len(self.seq_info)}")
        print(f"{'='*70}\n")

    def _build_sequence(self):
        self.sequences = []
        counter = 0
        align_root = os.path.join("align_vis", self.depth_source, "oakink1")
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
            length = seq_meta["length"]

            if length < self.min_motion_frames:
                continue

            if self.export_packages:
                save_path = os.path.join(self.export_root, f"seq_{seq_idx}.pt")
                if os.path.exists(save_path):
                    continue

            meta = {
                "dataset_id": "oakink1",
                "seq_idx": seq_idx,
                "length": length,
                "handside": "right",
                "is_ego": False
            }
            mask_info = {
                "valid": True,
                "bbx_xys": True,
                "spv_incam_only": False,
                "has_text": False,
                "has_img_mask": get_valid_mask(length, length),
                "hand_valid_mask": get_valid_mask(length, length),
            }

            hand_valid_mask = torch.zeros(length, 2, dtype=torch.bool)
            hand_valid_mask[:, 1] = True
            mask_info['hand_valid_mask'] = hand_valid_mask

            # rgb_frames = []
            align_depth_list = []

            coor_list = []
            gravity_vec = torch.tensor([0, 0, -1], dtype=torch.float32)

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
            cam_intr = self.get_cam_intr(dataset_idxs[0])
            first_img = torch.as_tensor(self.get_image(dataset_idxs[0]), dtype=torch.uint8)
            for i, idx in enumerate(dataset_idxs):
                hand_pose, global_orient_c, global_orient_w, hand_shape, trans_w, T = self._get_hand_info(idx)
                # T_c2w = invert_se3_batch(T[None])
                go_c[i, 1] = global_orient_c
                pose_c[i, 1] = hand_pose.view(-1)
                shape_c[i, 1] = hand_shape

                go_w[i, 1] = global_orient_w
                pose_w[i, 1] = hand_pose.view(-1)
                shape_w[i, 1] = hand_shape

                # OakInk hand_tsl is the wrist/root position. Convert it to
                # additive MANO translation so joints = mano_out.joints + transl.
                theta_w = torch.cat([global_orient_w.view(-1), hand_pose.view(-1)])
                hand_w = self.rMANO(theta_w[None], hand_shape[None])
                root_offset_w = hand_w.joints[0, 0].detach()
                transl_w[i, 1] = trans_w - root_offset_w

                _, trans_c = get_c_rootparam(
                    global_orient_w[None],
                    transl_w[i, 1][None],
                    T[None],
                    torch.zeros(3, dtype=trans_w.dtype, device=trans_w.device),
                )
                transl_c[i, 1] = trans_c
                """和side有关的2d condition"""
                joints_3d = self.get_joints_3d(idx)
                kp_np = persp_project(joints_3d, cam_intr)
                kp = torch.as_tensor(kp_np, dtype=torch.float32)
                kp2d[i, 1] = kp
                center = get_annot_center(kp_np)
                scale = get_annot_scale(kp_np, scale_factor=1.5)  # expand
                bbx[i, 1] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)

                
                # align_depth = self.get_align_depth(idx)
                
                # align_depth_list.append(align_depth)
                T_w2c[i] = T

            normed_T_w2c = normalize_T_w2c(T_w2c)
            cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])
            cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])  # (F, 3)
            R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)
            """ xy points 和 text
            TODO text还是無
            """
            obj_name, xy = self.points[seq_idx]
            coor_list.append({"obj": obj_name, 'xy': xy})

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
                print(f"[OAKINK1] Skipping seq {seq_idx}: metric_depth is None")
                continue
            try:
                ff_metric_depth_np, ff_xyz_map_np = prepare_alignment_depth(ff_metric_depth, depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({
                    "seq_idx": seq_idx,
                    "error": str(e),
                })
                print(f"[OAKINK1] Skipping seq {seq_idx}: {e}")
                continue
            ff_metric_depth = torch.as_tensor(ff_metric_depth_np, dtype=torch.float32)

            ff_hand_verts = self.get_verts_3d(ff_idx)  # (778, 3)
            ff_hand_faces = self.get_hand_faces(ff_idx)  # (M, 3)
            ff_obj_verts_can = self.get_obj_verts_can(ff_idx)  # (N, 3) canonical
            ff_obj_faces = self.get_obj_faces(ff_idx)  # (M, 3)
            ff_obj_transf = self.get_obj_transf(ff_idx)  # (4, 4) canon2cam

            # Transform object verts to camera space
            ff_obj_verts_can_homo = np.concatenate([ff_obj_verts_can, np.ones((ff_obj_verts_can.shape[0], 1))], axis=1)
            ff_obj_verts = (ff_obj_transf @ ff_obj_verts_can_homo.T).T[:, :3]  # (N, 3)

            ff_camera_intr = cam_intr.numpy()
            H, W = ff_metric_depth.shape

            # Scale intrinsics if depth resolution differs from original [848, 480]
            orig_w, orig_h = 848, 480
            if W != orig_w or H != orig_h:
                scale_x = W / orig_w
                scale_y = H / orig_h
                ff_camera_intr = ff_camera_intr.copy()
                ff_camera_intr[0, 0] *= scale_x  # fx
                ff_camera_intr[1, 1] *= scale_y  # fy
                ff_camera_intr[0, 2] *= scale_x  # cx
                ff_camera_intr[1, 2] *= scale_y  # cy
                print(f"[OAKINK1] Scaled intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")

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
            
            if not self.export_packages:  # 可视化深度对齐 和 计算metrics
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
                    title=f"OAKINK1 seq_{seq_idx} Aligned Depth",
                    save_path=os.path.join(detail_dir, f"seq_{seq_idx}_aligned.png"),
                    show=False,
                )

                alignment_metrics = dict(align_result.get("metrics", {}))
                alignment_metrics.update({
                    "dataset": "oakink1",
                    "depth_source": depth_source,
                    "seq_idx": int(seq_idx),
                    "sequence_key": f"{seq_meta['pk']}|{seq_meta['sid']}|{seq_meta['cam_id']}",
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
                print(f"[OAKINK1] Alignment failed for seq {seq_idx}: {align_result['error']}")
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
            if self.export_packages:
                os.makedirs(self.export_root, exist_ok=True)
                seq_idx = meta["seq_idx"]
                save_path = os.path.join(self.export_root, f"seq_{seq_idx}.pt")
                torch.save(seq_info, save_path)
            counter += 1
            print(f"oi1: {counter}")

            if self.light_weight_init:
                self.sequences.append(seq_info)
                if len(self.sequences) >= self.light_weight_len:
                    break

        # Save failed alignment seqs to JSON
        if self.align_failed_seqs:
            failed_path = os.path.join("common", "cache", self.name, "align_failed_oakink1.json")
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            with open(failed_path, "w") as f:
                json.dump(self.align_failed_seqs, f, indent=2)
            print(f"[OAKINK1] Saved {len(self.align_failed_seqs)} failed alignments to {failed_path}")

        if not self.export_packages and alignment_metrics_records:
            save_metrics_csv(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.csv"))
            save_metrics_json(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.json"))

    def _first_frame_mark(self):
        self.points_cache_idtf = f"{self.cache_identifier}_points"
        self.points_cache_path = os.path.join("common", "cache", self.name, f"{self.points_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.points_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.points_cache_path):
            with open(self.points_cache_path, "rb") as f:
                tmp = pickle.load(f)
                self.points = tmp['points']
            return

        points = {}
        for seq_id in self.seq2idxs:
            idx = self.seq2idxs[seq_id][0]
            T_obj = self.get_obj_transf(idx).astype(np.float32)  # (4, 4)  canon2cam
            center_cam = T_obj[:3, 3][None, :]  # (1, 3)

            cam_intr = self.get_cam_intr(idx)
            center_uv = persp_project(center_cam, cam_intr)[0].astype(np.float32)  # (2,)
            center_uv_ratio = center_uv / np.array([848, 480]) # 直接硬编码了，self.image_sizeshi 1920 1080应该是present cfg的锅

            points[seq_id] = (self.obj_id2name[self.get_obj_id(idx)]['name'], torch.as_tensor(center_uv_ratio, dtype=torch.float32))

            if False:
                first_frame_path = self.get_image_path(idx)
                img = cv2.imread(first_frame_path)
                h, w = img.shape[:2]
                u, v = float(center_uv[0]), float(center_uv[1])
                print("seq", seq_id, "idx", idx, "center_cam", center_cam, "center_uv", (u, v), "inside?",
                      (0 <= u < w and 0 <= v < h))

                x = int(center_uv[0])
                y = int(center_uv[1])
                cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
                h, w = img.shape[:2]
                scale = 0.5
                img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
                cv2.imshow("point_on_image", img_small)
                cv2.waitKey(0)

        self.points = points

        if self.use_cache:
            tmp = {"points": self.points}
            with open(self.points_cache_path, 'wb') as f:
                pickle.dump(tmp, f)

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict:
        """
        计算指定帧的右手 bounding box (oakink1 只有右手)
        返回: {"lh": None, "rh": [x1, y1, x2, y2]} (像素坐标)
        """
        cam_intr = self.get_cam_intr(dataset_idx)
        joints_3d = self.get_joints_3d(dataset_idx)
        kp2d = persp_project(joints_3d, cam_intr)

        x_min, y_min = kp2d.min(axis=0)
        x_max, y_max = kp2d.max(axis=0)

        pad = 20
        return {
            "lh": None,
            "rh": [
                float(x_min - pad), float(y_min - pad),
                float(x_max + pad), float(y_max + pad)
            ]
        }

    def _build_annot_info(self):
        """
        保存每个 seq 的基础标注信息到 json：
        obj_name, ratio, handside, intent, first_frame_path
        """
        dataset_name = type(self).__name__.lower()
        annot_info_dir = os.path.join("annot_frames_info", str(self.data_split))
        os.makedirs(annot_info_dir, exist_ok=True)
        self.annot_info_path = os.path.join(annot_info_dir, f"{dataset_name}.json")

        # 缓存：如果已经存在就直接读取
        if os.path.exists(self.annot_info_path):
            with open(self.annot_info_path, "r") as f:
                self.annot_info = json.load(f)
            return

        annot_info = {}
        for seq_id in self.seq2idxs:
            hand_side = "right"
            # idx = self.seq2idxs[seq_id][0]
            obj_name, xy = self.points[seq_id]

            intent_id = self.seq_info[seq_id]["pk"].split("/")[0].split("_")[1]
            intent = INTENT_MAPPING[intent_id]
            # first_frame_path = self.get_image_path(idx)
            max_frames = 8
            seq_dataset_idxs = self.seq2idxs[seq_id]
            picked = np.linspace(0, len(seq_dataset_idxs) - 1, max_frames, dtype=int)
            selected_idxs = [seq_dataset_idxs[i] for i in picked]
            frame_paths = [self.get_image_path(i) for i in selected_idxs]

            annot_info[seq_id] = {
                "obj_name": obj_name,
                "ratio": xy.tolist(),
                "handside": hand_side,
                "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                "intent": intent,
                "frame_paths": frame_paths,
            }

        self.annot_info = annot_info
        with open(self.annot_info_path, "w") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def _annotate_text(self):
        """
        用操作物体id和操作意图来写prompt
        """
        self.text_cache_idtf = f"{self.cache_identifier}_text"
        self.text_cache_path = os.path.join("common", "cache", self.name, f"{self.text_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.text_cache_path), exist_ok=True)

        if os.path.exists(self.text_cache_path):
            with open(self.text_cache_path, 'rb') as f:
                self.text = pickle.load(f)
        else:
            self.text = {}
            for seq_id in self.seq2idxs:
                hand_side = 'right'
                idx = self.seq2idxs[seq_id][0]
                obj_name, xy = self.points[seq_id] # 这个xy已经是ratio了
                intent_id = self.seq_info[seq_id]['pk'].split('/')[0].split('_')[1] # 意图id
                intent = INTENT_MAPPING[intent_id]
                first_frame_path = self.get_image_path(idx)

                prompt = (f"操作的物体及坐标:{obj_name},{xy.tolist()}\n"
                          f"操作手:{hand_side}\n"
                          f"操作：{intent}")
                print(prompt)
                messages = [{
                    'role': 'system',
                    'content': system_prompt
                }, {
                    'role': 'user',
                    'content': [{
                        "text": prompt
                    }, {
                        "image": f"file://{first_frame_path}"
                    }]
                }]
                response = dashscope.MultiModalConversation.call(api_key="sk-8d2bf07f303d44799209388a5122d38a",
                                                                 model="qwen3-vl-32b-instruct",
                                                                 messages=messages,
                                                                 result_format='message')
                print(response['output']['choices'][0]['message']['content'][0]['text'])
                self.text[seq_id] = response['output']['choices'][0]['message']['content'][0]['text']

            with open(self.text_cache_path, 'wb') as f:
                tmp = {'text': self.text}
                pickle.dump(tmp, f)

    def get_depth(self, idx):
        info = self.info_list[idx]
        pk, _, fid, vid = info
        cam_name = self.framedata_color_name[vid]

        depth_path = os.path.join(self.depth_root, pk, f"{cam_name}_{fid}.npy")

        if not os.path.exists(depth_path):
            print(depth_path)
            return None

        depth = np.load(depth_path).astype(np.float32)
        return depth

    def get_align_depth(self, idx, use_inverse=False):
        """
        读取用 VGGT 跑出来的对齐 depth
        返回:
            np.ndarray: (H, W), float32
            use_inverse: 如果VGGT输出的是disparity，设为True取倒数
        """
        info = self.info_list[idx]
        pk, _, fid, vid = info
        cam_name = self.framedata_color_name[vid]

        depth_root = os.path.join(self.extra_root, "OakInk", "depth_real")
        depth_path = os.path.join(depth_root, pk, f"{cam_name}_{fid}.npy")

        if not os.path.exists(depth_path):
            return None

        depth = np.load(depth_path).astype(np.float32)

        # 如果是disparity，取倒数转成depth
        if use_inverse:
            depth = 1.0 / np.clip(depth, 1e-6, None)

        # Resize to original image size [848, 480] if needed
        target_w, target_h = 848, 480
        if depth.shape != (target_h, target_w):
            import cv2
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return depth

    def _get_hand_info(self, idx):
        """融合了父类里的函数，这样就只用读一遍文件了"""
        general_info_path = os.path.join(self.root, "anno", "general_info", f"{self.info_str_list[idx]}.pkl")
        with open(general_info_path, "rb") as f:
            general_info = pickle.load(f)
        raw_hand_anno = general_info["hand_anno"]

        # === pose 部分：和原来的 get_mano_pose 完全一致 ===
        raw_hand_pose = raw_hand_anno["hand_pose"].reshape((16, 4))  # quat (16, 4)
        _wrist, _remain = raw_hand_pose[0, :], raw_hand_pose[1:, :]
        cam_extr = general_info["cam_extr"]  # SE3 (4, 4)
        extr_R = cam_extr[:3, :3]  # (3, 3)

        wrist_R = extr_R.matmul(quat_to_rotmat(_wrist))  # (3, 3)
        wrist = rotmat_to_aa(wrist_R).unsqueeze(0)  # (1, 3)
        remain = quat_to_aa(_remain)  # (15, 3)

        # === shape 部分：和原来的 get_mano_shape 一样 ===
        hand_shape = raw_hand_anno["hand_shape"]
        hand_transl = raw_hand_anno['hand_tsl']

        cam_extr = general_info["cam_extr"]

        _wrist_w = quat_to_aa(_wrist)

        return remain, wrist, _wrist_w, hand_shape, hand_transl, cam_extr

    def get_seq_length_stats(self):
        """
        统计所有 sequence 的长度分布。
        返回:
            dict:
                num_seqs: seq 数量
                mean: 平均长度
                min: 最短长度
                max: 最长长度
                lengths: 所有长度 list[int]
        """
        lengths = [seq_meta["length"] for seq_meta in getattr(self, "seq_info", [])]

        if len(lengths) == 0:
            return {
                "num_seqs": 0,
                "mean": 0.0,
                "min": 0,
                "max": 0,
                "lengths": [],
            }

        arr = np.asarray(lengths, dtype=np.float64)
        return {
            "num_seqs": int(arr.size),
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "lengths": lengths,
        }
