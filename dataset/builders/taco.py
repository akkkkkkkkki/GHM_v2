import os
import pickle
import json
import cv2
import torch
import dashscope
import numpy as np
from tqdm import cli
import gc


from third_party.HandInfra.lib.utils.transform import (
    persp_project,
    get_annot_center,
    get_annot_scale,
    SE3_transform,
    aa_to_rotmat,
    rotmat_to_aa,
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
import nvdiffrast.torch as dr
from third_party.HandInfra.lib.datasets.taco_hho import TACOBimanual

system_prompt = """
    你是一个视觉文本标记大师。我希望你能够根据我提供的每一份信息，输出一句文字描述。
    以下是对该任务的具体描述：
    我会给你一张初始状态的图片，两只手操作的物体名称以及物体在图片中的位置. 以及一个接下来进行的操作动词。 操作只发生在给出的物体之间。
    你需要输出一段合理流畅的人手对该段操作的文字描述. 
    
    要求：
    1. 对序列的描述不得漏掉任何信息。!!不可输出任何其他内容!!, 保持在100字以内。
    2. 文字描述中一旦涉及到某具体物体时, 需要通过阅读图片对该物体做出详细的外观描述。
    3. 不得加入任何未知信息，所有的描述必须带有精确信息，例如"一个位置"这样模糊的词不能要。
    4. 不得加入任何你的主观评价和推测，只需要对手操作物体的这个过程进行描述即可。
    5. 不需要任何关于操作者的描述。
    6. 所有描述中第一次涉及所操作物体时请在其之后预留坐标占位符"<x,y>"，例如【白色碗<x,y>】，不用显式写位于什么什么，不需要填入值。
    
    信息如下：
"""


class TACO(TACOBimanual):

    def __init__(self, cfg, export_packages: bool = False):
        super().__init__(cfg)

        self.extra_root = "/mnt/archive/users/qiuyang/gen_hand/extra"
        self.depth_source = cfg.get("DEPTH_SOURCE", "vggt")
        self.excluded_cams = ['22139914', '22139908', '22139906', '21218078']  # 不要太远的相机视角
        self.light_weight_init = True
        self.light_weight_len = 1
        self.min_motion_frames = 60

        if self.depth_source not in {"vggt", "metric3d", "da3", "moge"}:
            raise ValueError(
                f"Unsupported DEPTH_SOURCE: {self.depth_source}. "
                "Expected one of {'vggt', 'metric3d', 'da3', 'moge'}."
            )
        self.depth_root = "/mnt/archive/users/qiuyang/gen_hand/" + self.depth_source

        self.export_packages = export_packages
        self.export_root = os.path.join(
            "/mnt/archive/users/qiuyang/gen_hand/packages",
            "taco",
            str(self.data_split),
        )
        if self.export_packages:
            os.makedirs(self.export_root, exist_ok=True)

        # Depth alignment
        self.glctx = dr.RasterizeCudaContext()
        self.align_failed_seqs = []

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

        # Temporary mapping: (triplet, seq_name, cam_id) -> [(dataset_idx, frame_id), ...]
        temp_mapping = {}

        for dataset_idx, annot in enumerate(self.annotations):
            # The key for a bimanual sequence does not include hand_side.
            # if annot['camID'] == 'ego':
            #     continue   先别跳过这个，之后可以再filter
            if annot['camID'] in self.excluded_cams:
                continue

            seq_key = (
                annot['taskTriplet'],
                annot['videoTime'],
                annot['camID'],
            )

            if seq_key not in temp_mapping:
                temp_mapping[seq_key] = []

            # Store the dataset index and original frame number for sorting.
            temp_mapping[seq_key].append((dataset_idx, annot['frame_idx']))

        # Build the final sequence data structures
        self.seq_info = []
        self.seq2idxs = {}
        seq_idx_counter = 0

        for seq_key, frame_data in temp_mapping.items():
            # Sort by frame_id to ensure temporal order
            frame_data.sort(key=lambda x: x[1])

            # Check that original frame indices are consecutive
            # orig_frame_idxs = [x[1] for x in frame_data]
            # for prev_f, curr_f in zip(orig_frame_idxs, orig_frame_idxs[1:]):
            #     if curr_f != prev_f + 1:
            #         print(f"[TACO] Non-consecutive frame_idx in sequence {seq_key}: {prev_f} -> {curr_f}")
            #         non_consecutive += 1
            #         continue

            # Extract the sorted dataset indices
            dataset_idxs = [x[0] for x in frame_data]

            sequence_info = {
                "seq_idx": seq_idx_counter,
                "taskTriplet": seq_key[0],
                "videoTime": seq_key[1],
                "camID": seq_key[2],
                "frame_idxs": dataset_idxs,
                "length": len(dataset_idxs)
            }

            self.seq_info.append(sequence_info)
            self.seq2idxs[seq_idx_counter] = dataset_idxs
            seq_idx_counter += 1

        # 🔍 调整第一帧（实时检测，和其他数据集一样）
        self._adjust_seqs_first_frame(min_ratio=1.0, max_search=50)

        # Save to cache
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
        from .check_first_frame_hand import TACOFirstFrameChecker

        checker = TACOFirstFrameChecker(self)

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
                new_seq_meta['seq_idx'] = new_seq_idx_counter  # 关键修改：重新分配连续的索引
                new_seq_meta['length'] = new_length
                new_seq_meta['frame_idxs'] = new_dataset_idxs  # 同步更新 frame_idxs

                new_seq_info.append(new_seq_meta)
                new_seq2idxs[new_seq_idx_counter] = new_dataset_idxs
                new_seq_idx_counter += 1  # 递增计数器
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
        """
        self.sequences: list[dict]，每个元素是该sequence的所有信息
        self.seq2idxs: dict, key: seq_cnt, value:list[dataset_idxs]
            sequence_info = {
                "seq_idx",
                "taskTriplet"
                "videoTime"
                "camID"
                "frame_idxs"
                "length"
            }
        """
        self.sequences = []
        counter = 0
        align_root = os.path.join("align_vis", self.depth_source, "taco")
        summary_dir = os.path.join(align_root, "summary")
        detail_dir = os.path.join(align_root, "detail")
        metrics_dir = os.path.join(align_root, "metrics")
        os.makedirs(summary_dir, exist_ok=True)
        os.makedirs(detail_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)
        alignment_metrics_records = []
        for seq_info in self.seq_info: # TODO debug写的 [296:297]
            seq_id = seq_info['seq_idx']
            task_name = seq_info['taskTriplet']
            dataset_idxs = seq_info['frame_idxs']
            length = seq_info['length']

            if length < self.min_motion_frames:
                continue

            if self.export_packages:
                save_path = os.path.join(self.export_root, f"seq_{seq_id}.pt")
                if os.path.exists(save_path):
                    continue

            handside = "both"  # taco所有都是双手操作？ 好像是
            meta = {
                "dataset_id": "taco",
                "seq_id": seq_id,
                "length": length,
                "handside": handside,
                "is_ego": seq_info['camID'] == 'ego'
            }
            mask_info = {
                "valid": True, 
                "bbx_xys": True, 
                "spv_incam_only": False, 
                "has_text": True,
                "hand_valid_mask": torch.ones(length, 2, dtype=torch.bool)
            }

            hand_valid_mask = torch.ones(length, 2, dtype=torch.bool)
            has_img_mask = torch.ones(length, 2, dtype=torch.bool)

            rgb_frames = []
            # metric_depth_list = []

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

            first_img = torch.as_tensor(self.get_image(dataset_idxs[0]), dtype=torch.uint8)

            hand_missing = {"left": [], "right": []}  # TACO 是不是不会missing？
            cam_intr = self.get_cam_intr(dataset_idxs[0])
            for i, idx in enumerate(dataset_idxs):
                data = self.annotations[idx]
                T_w2c_ = torch.as_tensor(data["cam_extr"], dtype=torch.float32)
                cam_extr_rot = T_w2c_[:3, :3]
                """
                =======check 是否缺失手的文件
                """
                handpose_l = torch.as_tensor(data["hand_pose_l"], dtype=torch.float32)
                handpose_r = torch.as_tensor(data["hand_pose_r"], dtype=torch.float32)
                pose_w[i, 0] = handpose_l[3:]
                pose_w[i, 1] = handpose_r[3:]
                go_w[i, 0] = handpose_l[:3]
                go_w[i, 1] = handpose_r[:3]
                shape_w[i, 0] = torch.as_tensor(data["hand_shape_l"], dtype=torch.float32)
                shape_w[i, 1] = torch.as_tensor(data["hand_shape_r"], dtype=torch.float32)

                for s_idx, side in enumerate(['left', 'right']):
                    if side == 'left':
                        mano = self.mano_layer_left
                        handtrans_w = data['hand_trans_l']
                    else:
                        mano = self.mano_layer_right
                        handtrans_w = data['hand_trans_r']

                    # TACO hand_trans is the wrist/root position. Store the MANO
                    # additive translation so joints_world = mano_out.joints + transl.
                    theta_w = torch.cat([go_w[i, s_idx], pose_w[i, s_idx]])
                    hand_w = mano(theta_w[None], shape_w[i, s_idx][None])
                    mano_root_offset_w = hand_w.joints[0, 0].detach().cpu()
                    raw_transl_w = torch.as_tensor(handtrans_w, dtype=torch.float32)
                    transl_w[i, s_idx] = raw_transl_w - mano_root_offset_w

                    # 按照父类 taco_hho.py 的逻辑：
                    # 1. 转换 global_orient 到相机坐标系
                    global_orient_mat = aa_to_rotmat(go_w[i, s_idx].unsqueeze(0)).squeeze(0)
                    global_orient_mat_c = torch.matmul(cam_extr_rot, global_orient_mat)
                    global_orient_c = rotmat_to_aa(global_orient_mat_c.unsqueeze(0)).squeeze(0)

                    go_c[i, s_idx] = global_orient_c
                    pose_c[i, s_idx] = pose_w[i, s_idx]
                    shape_c[i, s_idx] = shape_w[i, s_idx]

                    # 2. 用相机坐标系的参数做 MANO 前向传播
                    theta_c = torch.cat([global_orient_c, pose_c[i, s_idx]])
                    hand = mano(theta_c[None], shape_c[i, s_idx][None])

                    # 3. 转换 trans 到相机坐标系
                    trans_world = handtrans_w[np.newaxis, :]
                    trans_cam = SE3_transform(trans_world, data["cam_extr"]).squeeze(0)

                    # 4. 计算 final_trans（减去 MANO root offset）
                    mano_root_offset = hand.joints[0, 0].numpy()
                    final_trans = trans_cam - mano_root_offset
                    transl_c[i, s_idx] = torch.from_numpy(final_trans).float()

                    """和side有关的2d condition"""
                    joints_cam = hand.joints[0].numpy() + final_trans
                    kp_np = persp_project(joints_cam, cam_intr)
                    kp = torch.as_tensor(kp_np, dtype=torch.float32)
                    kp2d[i, s_idx] = kp
                    center = get_annot_center(kp_np)
                    scale = get_annot_scale(kp_np, scale_factor=1.5)
                    bbx[i, s_idx] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)

                image_path = self.get_image_path(idx)
                if not os.path.exists(image_path):
                    print(f"ERROR in get image, {task_name}, {seq_info['camID']}")
                    has_img_mask[i] = False
                # rgb_frames.append(img)
                T_w2c[i] = T_w2c_

            normed_T_w2c = normalize_T_w2c(T_w2c)
            cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])
            cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])  # (F, 3)
            R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)
            """ xy points 和 text
            TODO text
            """
            xy = self.points[seq_id]
            xy_r = xy['right']
            xy_l = xy['left']
            _, left, right = self.parse_task_triplet(task_name)
            coor_list.append({"obj": left, "xy": xy_l})
            coor_list.append({"obj": right, "xy": xy_r})

            """
            ===对齐深度===
            """
            cam_intr = torch.as_tensor(cam_intr, dtype=torch.float32)

            # 开关：选择深度来源，由构建数据集时的 cfg.DEPTH_SOURCE 控制
            depth_source = self.depth_source
            if depth_source == "vggt":
                metric_depth_first = self.get_align_depth(dataset_idxs[0], is_ego=(seq_info['camID'] == 'ego'))
            else:
                metric_depth_first = self.get_depth(dataset_idxs[0])

            if metric_depth_first is None:
                print(f"[TACO] seq {seq_id}: metric depth not found, skipping")
                continue
            try:
                metric_depth_first, metric_xyz_first = prepare_alignment_depth(metric_depth_first, depth_source)
            except ValueError as e:
                self.align_failed_seqs.append({
                    "seq_id": seq_id,
                    "task_name": task_name,
                    "error": str(e),
                })
                print(f"[TACO] seq {seq_id}: {e}, skipping")
                continue

            ff_idx = dataset_idxs[0]
            H, W = metric_depth_first.shape
            ff_cam_intr = cam_intr.numpy()

            # Scale intrinsics if depth resolution differs from original image size
            orig_w, orig_h = self.get_raw_img_size(ff_idx)
            if W != orig_w or H != orig_h:
                scale_x = W / orig_w
                scale_y = H / orig_h
                ff_cam_intr = ff_cam_intr.copy()
                ff_cam_intr[0, 0] *= scale_x  # fx
                ff_cam_intr[1, 1] *= scale_y  # fy
                ff_cam_intr[0, 2] *= scale_x  # cx
                ff_cam_intr[1, 2] *= scale_y  # cy
                print(f"[TACO] Scaled intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")

            # 拿手数据
            all_hand_verts = []
            all_hand_faces = []
            ff_hand_faces = self.get_hand_faces(ff_idx)  # (2, F, 3)

            for s_idx, side in enumerate(['left', 'right']):
                mano = self.mano_layer_left if side == 'left' else self.mano_layer_right
                theta_c = torch.cat([go_c[0, s_idx], pose_c[0, s_idx]])
                hand = mano(theta_c[None], shape_c[0, s_idx][None])
                hand_verts = hand.verts[0].numpy() + transl_c[0, s_idx].numpy()
                all_hand_verts.append(hand_verts)
                all_hand_faces.append(ff_hand_faces[s_idx])

            merged_hand_verts = np.concatenate(all_hand_verts, axis=0)
            merged_hand_faces = np.concatenate([
                all_hand_faces[0],
                all_hand_faces[1] + len(all_hand_verts[0])
            ], axis=0)

            # 拿obj数据
            all_obj_verts = []
            all_obj_faces = []
            try:
                verts_l, verts_r = self.get_obj_verts_can(ff_idx)
                faces_l, faces_r = self.get_obj_faces(ff_idx)
                obj_transf = self.get_obj_transf(ff_idx)  # (2, 4, 4) - already in camera coords!

                for obj_idx, (verts_can, faces, transf_cam) in enumerate([
                    (verts_l, faces_l, obj_transf[0]),
                    (verts_r, faces_r, obj_transf[1])
                ]):
                    if verts_can is not None and faces is not None:
                        # Transform: canonical -> camera (obj_transf already includes cam_extr)
                        verts_can_homo = np.concatenate([verts_can, np.ones((verts_can.shape[0], 1))], axis=1)
                        verts_cam = (transf_cam @ verts_can_homo.T).T[:, :3]
                        all_obj_verts.append(verts_cam.astype(np.float32))
                        all_obj_faces.append(faces)
            except Exception as e:
                print(f"[TACO] seq {seq_id}: failed to get object mesh: {e}")
                all_obj_verts = []
                all_obj_faces = []

            # flatten并merge
            if len(all_obj_verts) > 0:
                merged_obj_verts = np.concatenate(all_obj_verts, axis=0)
                offset = 0
                merged_obj_faces_list = []
                for i, faces in enumerate(all_obj_faces):
                    merged_obj_faces_list.append(faces + offset)
                    offset += len(all_obj_verts[i])
                merged_obj_faces = np.concatenate(merged_obj_faces_list, axis=0)
            else:
                merged_obj_verts = None
                merged_obj_faces = None

            # Align depth
            align_result = align_depth_to_mesh(
                metric_depth=metric_depth_first,
                hand_verts=merged_hand_verts,
                hand_faces=merged_hand_faces,
                obj_verts=merged_obj_verts,
                obj_faces=merged_obj_faces,
                K=ff_cam_intr,
                H=H,
                W=W,
                glctx=self.glctx,
            )
            

            if not self.export_packages:  # 可视化深度对齐
                from .align_utils import visualize_alignment, visualize_depth_detail

                visualize_alignment(
                    metric_depth=metric_depth_first,
                    aligned_depth=align_result["aligned_depth"],
                    rendered_depth=align_result["rendered_depth"],
                    scale=align_result["scale"],
                    save_path=os.path.join(summary_dir, f"seq_{seq_id}.png"),
                    show=False,
                )
                # 单独可视化对齐后的深度图
                visualize_depth_detail(
                    align_result["aligned_depth"],
                    title=f"TACO seq_{seq_id} Aligned Depth",
                    save_path=os.path.join(detail_dir, f"seq_{seq_id}_aligned.png"),
                    show=False,
                )

                alignment_metrics = dict(align_result.get("metrics", {}))
                alignment_metrics.update({
                    "dataset": "taco",
                    "depth_source": depth_source,
                    "seq_idx": int(seq_id),
                    "sequence_key": f"{seq_info['taskTriplet']}|{seq_info['videoTime']}|{seq_info['camID']}",
                    "success": bool(align_result["success"]),
                    "error": align_result["error"],
                    "scale": float(align_result["scale"]),
                })
                alignment_metrics_records.append(alignment_metrics)
                save_metrics_json(
                    alignment_metrics,
                    os.path.join(metrics_dir, f"seq_{seq_id}.json"),
                )

            if not align_result["success"]:
                self.align_failed_seqs.append({
                    "seq_id": seq_id,
                    "task_name": task_name,
                    "error": align_result["error"],
                })
                print(f"[TACO] seq {seq_id}: alignment failed - {align_result['error']}, skipping")
                continue

            xyzmap = build_aligned_xyz_map(
                aligned_depth=align_result["aligned_depth"],
                cam_intr=cam_intr,
                depth_source=depth_source,
                source_xyz_map=metric_xyz_first,
                scale=align_result["scale"],
                is_minimeter=False,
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
            # imgseq = torch.stack(rgb_frames)
            mask_info['has_img_mask'] = has_img_mask
            clip_info = {
                'meta': meta,
                'length': length,
                'mano_params_c': mano_params_c,
                'mano_params_w': mano_params_w,
                'R_c2gv': R_c2gv,
                'gravity_vec': gravity_vec,
                'bbx_xys': bbx,
                'K_fullimg': cam_intr,
                'first_img': first_img,
                'xyzmap': xyzmap,
                # 'alignment_metrics': alignment_metrics,
                'kp2d': kp2d,
                'cam_angvel': cam_angvel,
                'cam_tvel': cam_tvel,
                'T_w2c': normed_T_w2c,
                'mask': mask_info,
            }
            print(f"taco: {counter}")
            counter += 1
            if self.export_packages:
                os.makedirs(self.export_root, exist_ok=True)
                save_path = os.path.join(self.export_root, f"seq_{seq_id}.pt")
                torch.save(clip_info, save_path)

            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    break

        # Save failed alignment sequences to JSON
        if self.align_failed_seqs:
            failed_json_path = os.path.join(self.export_root, "align_failed_seqs.json")
            with open(failed_json_path, "w") as f:
                json.dump(self.align_failed_seqs, f, indent=2)
            print(f"[TACO] Saved {len(self.align_failed_seqs)} failed alignments to {failed_json_path}")

        if not self.export_packages:
            save_metrics_csv(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.csv"))
            save_metrics_json(alignment_metrics_records, os.path.join(metrics_dir, "align_metrics.json"))

    def _first_frame_mark(self):
        """
        用 TACO 提供的 object pose（tool / target 的 4x4 位姿）+ 相机外参，取物体中心投影到 2D；
        self.points: key: seq_id
        """
        self.points_cache_idtf = f"{self.cache_identifier}_points"
        self.points_cache_path = os.path.join("common", "cache", self.name, f"{self.points_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.points_cache_path), exist_ok=True)

        if self.use_cache and os.path.exists(self.points_cache_path):
            with open(self.points_cache_path, "rb") as f:
                tmp = pickle.load(f)
                self.points = tmp['points']
            return

        points = {}

        for seq_info in self.seq_info:
            seq_id = seq_info["seq_idx"]
            idxs = seq_info["frame_idxs"]
            if not idxs:
                continue

            idx = idxs[0]
            annot0 = self.annotations[idx]
            cam_extr = annot0["cam_extr"].astype(np.float32)
            cam_intr = self.get_cam_intr(idx)

            def proj_center(obj_transf_world):
                obj_Tw = obj_transf_world.astype(np.float32)  # canon->world
                obj_Tc = cam_extr @ obj_Tw  # canon->cam
                center_cam = obj_Tc[:3, 3][None, :]  # (1, 3)
                return persp_project(center_cam, cam_intr)[0].astype(np.float32)

            xy_l = None
            if "obj_transf_l" in annot0:
                xy_l = proj_center(annot0["obj_transf_l"])

            xy_r = None
            if "obj_transf_r" in annot0:
                xy_r = proj_center(annot0["obj_transf_r"])

            if xy_r is not None and xy_l is not None:
                raw_img_size = self.get_raw_img_size(idx) # 好像taco的ego是1920*1080； allo是4096*3000
                xy_l_ratio = xy_l / np.array(raw_img_size)
                xy_r_ratio = xy_r / np.array(raw_img_size)
                points[seq_id] = {
                    "left": torch.as_tensor(xy_l_ratio, dtype=torch.float32),
                    "right": torch.as_tensor(xy_r_ratio, dtype=torch.float32)
                }
            else:
                print("taco.py self._frist_frame_mark(), No obj pose provided!")
                return None
            """
            可视化代码
            first_frame_path = self.get_image_path(idx)
            img = cv2.imread(first_frame_path)
            if img is not None:
                # tool（右手物体）- 红色
                x_t, y_t = int(xy_tool[0]), int(xy_tool[1])
                cv2.circle(img, (x_t, y_t), 6, (0, 0, 255), -1)

                # target（左手物体）- 绿色
                x_g, y_g = int(xy_target[0]), int(xy_target[1])
                cv2.circle(img, (x_g, y_g), 6, (0, 255, 0), -1)

                h, w = img.shape[:2]
                scale = 0.2
                img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
                cv2.imshow("point_on_image", img_small)
                cv2.waitKey(0)  
            """
        self.points = points

        if self.use_cache:
            tmp = {"points": self.points}
            with open(self.points_cache_path, "wb") as f:
                pickle.dump(tmp, f)

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict:
        """
        计算指定帧的左右手 bounding box
        返回: {"lh": [x1, y1, x2, y2], "rh": [x1, y1, x2, y2]} (像素坐标)
        """
        data = self.annotations[dataset_idx]
        cam_intr = self.get_cam_intr(dataset_idx)
        cam_extr_rot = torch.as_tensor(data["cam_extr"][:3, :3], dtype=torch.float32)

        result = {"lh": None, "rh": None}

        for s_idx, (side, key) in enumerate([('left', 'lh'), ('right', 'rh')]):
            try:
                if side == 'left':
                    mano = self.mano_layer_left
                    handtrans_w = data['hand_trans_l']
                    go_w = torch.as_tensor(data["hand_pose_l"][:3], dtype=torch.float32)
                    pose = torch.as_tensor(data["hand_pose_l"][3:], dtype=torch.float32)
                    shape = torch.as_tensor(data["hand_shape_l"], dtype=torch.float32)
                else:
                    mano = self.mano_layer_right
                    handtrans_w = data['hand_trans_r']
                    go_w = torch.as_tensor(data["hand_pose_r"][:3], dtype=torch.float32)
                    pose = torch.as_tensor(data["hand_pose_r"][3:], dtype=torch.float32)
                    shape = torch.as_tensor(data["hand_shape_r"], dtype=torch.float32)

                global_orient_mat = aa_to_rotmat(go_w.unsqueeze(0)).squeeze(0)
                global_orient_mat_c = torch.matmul(cam_extr_rot, global_orient_mat)
                global_orient_c = rotmat_to_aa(global_orient_mat_c.unsqueeze(0)).squeeze(0)

                theta_c = torch.cat([global_orient_c, pose])
                hand = mano(theta_c[None], shape[None])

                trans_world = handtrans_w[np.newaxis, :]
                trans_cam = SE3_transform(trans_world, data["cam_extr"]).squeeze(0)
                mano_root_offset = hand.joints[0, 0].numpy()
                final_trans = trans_cam - mano_root_offset

                joints_cam = hand.joints[0].numpy() + final_trans
                kp2d = persp_project(joints_cam, cam_intr)

                x_min, y_min = kp2d.min(axis=0)
                x_max, y_max = kp2d.max(axis=0)

                pad = 20
                result[key] = [
                    float(x_min - pad), float(y_min - pad),
                    float(x_max + pad), float(y_max + pad)
                ]
            except Exception:
                result[key] = None

        return result

    def _is_valid_image_idx(self, dataset_idx: int) -> bool:
        image_path = self.get_image_path(dataset_idx)
        if not os.path.exists(image_path):
            return False
        img = cv2.imread(image_path)
        return img is not None

    def _select_valid_sampled_idxs(self, idxs: list[int], max_frames: int) -> list[int]:
        if not idxs:
            return []

        picked_positions = np.linspace(0, len(idxs) - 1, max_frames, dtype=int)
        validity_cache = {}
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

    def _build_annot_info(self):
        """
        保存每个 seq 的基础标注信息到 json：
        task_triplet, verb/objects, points, first_frame_path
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
        for seq_info in self.seq_info:
            seq_id = seq_info["seq_idx"]
            idxs = seq_info["frame_idxs"]
            if not idxs:
                continue

            triple = seq_info["taskTriplet"]
            verb, left_obj, right_obj = self.parse_task_triplet(triple)
            # 采用序列的中间帧作为代表帧，便于捕捉动作过程
            # mid_frame_idx = idxs[len(idxs) // 2]
            # first_frame_path = self.get_image_path(mid_frame_idx)
            max_frames = 8
            selected_idxs = self._select_valid_sampled_idxs(idxs, max_frames)
            if not selected_idxs:
                continue
            frame_paths = [str(self.get_image_path(i)) for i in selected_idxs]

            xy = self.points.get(seq_id)
            if xy is None:
                continue

            left_xy = xy.get("left")
            right_xy = xy.get("right")
            if left_xy is None or right_xy is None:
                continue

            left_ratio = left_xy.tolist() if hasattr(left_xy, "tolist") else [float(left_xy[0]), float(left_xy[1])]
            right_ratio = right_xy.tolist() if hasattr(right_xy, "tolist") else [float(right_xy[0]), float(right_xy[1])]

            annot_info[seq_id] = {
                "task_triplet": triple,
                "verb": verb,
                "left_obj": left_obj,
                "right_obj": right_obj,
                "points": {
                    "left": left_ratio,
                    "right": right_ratio,
                },
                "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                "handside": "both",
                "frame_paths": frame_paths,
            }

        self.annot_info = annot_info
        with open(self.annot_info_path, "w") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def _annotate_text(self):
        self.text_cache_idtf = f"{self.cache_identifier}_text"
        self.text_cache_path = os.path.join("common", "cache", self.name, f"{self.text_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.text_cache_path), exist_ok=True)

        if os.path.exists(self.text_cache_path):
            with open(self.text_cache_path, 'rb') as f:
                self.text = pickle.load(f)
        else:
            self.text = {}
            for seq_info in self.seq_info:
                seq_id = seq_info['seq_idx']
                triple = seq_info['taskTriplet']
                hand_side = 'both'
                first_frame_path = self.get_image_path(seq_info['frame_idxs'][0])
                xy = self.points[seq_id]
                xy_r = xy['right']
                xy_l = xy['left']
                verb, l_obj, r_obj = self.parse_task_triplet(triple)

                # 可视化
                if False:
                    img = cv2.imread(first_frame_path)
                    if img is not None:
                        # tool（右手物体）- 红色
                        x_t, y_t = int(xy_r[0]), int(xy_l[1])
                        cv2.circle(img, (x_t, y_t), 6, (0, 0, 255), -1)

                        # target（左手物体）- 绿色
                        x_g, y_g = int(xy_r[0]), int(xy_r[1])
                        cv2.circle(img, (x_g, y_g), 6, (0, 255, 0), -1)

                        h, w = img.shape[:2]
                        scale = 0.2
                        img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
                        cv2.imshow("point_on_image", img_small)
                        cv2.waitKey(0)

                prompt = (f"左手操作的物体及坐标:{l_obj},{xy_l}\n"
                          f"右手操作的物体及坐标:{r_obj},{xy_r}\n"
                          f"操作手:{hand_side}\n"
                          f"动作：{verb}")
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
        annot = self.annotations[idx]
        task_triplet = annot["taskTriplet"]
        seq_name = annot["videoTime"]
        cam_id = annot["camID"]
        frame_idx = annot["frame_idx"]  # 0-based

        if cam_id == 'ego':
            depth_root = os.path.join(self.depth_root, "TACO_EGO")
            depth_path = os.path.join(
                depth_root,
                task_triplet,
                seq_name,
                f"color_{frame_idx + 1:05d}.npy",
            )
        else:
            depth_root = os.path.join(self.depth_root, "TACO")
            depth_path = os.path.join(
                depth_root,
                task_triplet,
                seq_name,
                cam_id,
                f"color_{frame_idx + 1:05d}.npy",
            )

        if not os.path.exists(depth_path):
            print(f"[TACO.get_depth] depth file not found: {depth_path}")
            return None

        depth = np.load(depth_path).astype(np.float32)
        return depth

    def get_align_depth(self, idx, is_ego=False, use_inverse=False):
        """
        读取用 VGGT 跑出来的对齐 depth（TACO_a）
        返回:
            np.ndarray: (H, W), float32
            use_inverse: 如果VGGT输出的是disparity，设为True取倒数
        """
        annot = self.annotations[idx]
        task_triplet = annot["taskTriplet"]
        seq_name = annot["videoTime"]
        cam_id = annot["camID"]
        frame_idx = annot["frame_idx"]  # 0-based

        if is_ego:
            depth_root = os.path.join(self.extra_root, "TACO_e", "depth_real")
            depth_path = os.path.join(
                depth_root,
                task_triplet,
                seq_name,
                f"color_{frame_idx + 1:05d}.npy",
            )
        else:
            depth_root = os.path.join(self.extra_root, "TACO_a", "depth_real")
            depth_path = os.path.join(
                depth_root,
                task_triplet,
                seq_name,
                cam_id,
                f"color_{frame_idx + 1:05d}.npy",
            )

        if not os.path.exists(depth_path):
            print(f"[TACO.get_align_depth] depth file not found: {depth_path}")
            return None

        depth = np.load(depth_path).astype(np.float32)

        # 如果是disparity，取倒数转成depth
        if use_inverse:
            depth = 1.0 / np.clip(depth, 1e-6, None)

        # Resize to original image size if needed
        target_w, target_h = self.get_raw_img_size(idx)
        if depth.shape != (target_h, target_w):
            import cv2
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return depth

    def parse_task_triplet(self, triplet_str: str):
        s = triplet_str.strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]  # 去掉括号
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 3:
            raise ValueError(f"taskTriplet 解析失败: {triplet_str}")
        verb, right, left = parts
        return verb, left, right  # 动作, 右手物体(tool), 左手物体(target)

    def get_seq_length_stats(self):
        """
        统计 sequence 的长度分布。
        返回:
            dict:
                num_seqs: seq 数量
                mean: 平均长度
                min: 最短长度
                max: 最长长度
                lengths: 所有长度 list[int]
        """
        lengths = [seq_info["length"] for seq_info in getattr(self, "seq_info", [])]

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
