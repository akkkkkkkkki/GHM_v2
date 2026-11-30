"""
轻量级工具：检测每个seq的第一帧是否有手在图像内

使用方法:
1. 在数据集类的 __init__ 中，在 _build_cache() 和 _first_frame_mark() 之间调用:
   self._validate_first_frame_hands()

2. 或者在外部独立运行检测
"""

import numpy as np
import torch
import os
from third_party.HandInfra.lib.utils.transform import persp_project, get_annot_center, get_annot_scale, SE3_transform, aa_to_rotmat, rotmat_to_aa


class FirstFrameHandChecker:
    """
    检测第一帧手的可见性的工具类
    """

    @staticmethod
    def compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou'):
        """
        计算bbox有多少比例在图像内

        Args:
            cx, cy: bbox中心坐标
            scale: bbox尺度 (HandInfra中通常是边长)
            H, W: 图像高度和宽度
            method: 'iou' (面积交并比) 或 'center' (只看中心点)

        Returns:
            float: [0, 1] 范围内的比例
        """
        if method == 'center':
            # 简单方法：只检查中心点是否在图像内
            if 0 <= cx < W and 0 <= cy < H:
                return 1.0
            else:
                return 0.0

        elif method == 'iou':
            # 精确方法：计算bbox与图像的交集面积占bbox的比例
            # 假设bbox是以(cx, cy)为中心、边长为scale的正方形
            half = scale / 2.0

            # bbox的边界
            bbox_left = cx - half
            bbox_right = cx + half
            bbox_top = cy - half
            bbox_bottom = cy + half

            # 与图像的交集
            intersect_left = max(0, bbox_left)
            intersect_right = min(W, bbox_right)
            intersect_top = max(0, bbox_top)
            intersect_bottom = min(H, bbox_bottom)

            # 检查是否有交集
            if intersect_right <= intersect_left or intersect_bottom <= intersect_top:
                return 0.0  # 完全在图像外

            # 计算交集面积
            intersect_area = (intersect_right - intersect_left) * (intersect_bottom - intersect_top)
            bbox_area = scale * scale

            if bbox_area <= 0:
                return 0.0

            ratio = intersect_area / bbox_area
            return ratio

        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def print_statistics(stats, invalid_seqs, dataset_name="Dataset"):
        """打印统计信息"""
        print(f"\n{'='*60}")
        print(f"[{dataset_name}] First Frame Hand Visibility Check")
        print(f"{'='*60}")
        print(f"Total sequences: {stats['total']}")
        print(f"Valid (hand visible): {stats['valid']} ({stats['valid']/max(stats['total'],1)*100:.1f}%)")
        print(f"Invalid (hand not visible): {stats['invalid']} ({stats['invalid']/max(stats['total'],1)*100:.1f}%)")
        print(f"{'='*60}\n")


class HOI4DFirstFrameChecker(FirstFrameHandChecker):
    """HOI4D 数据集的第一帧手检测"""

    def __init__(self, dataset):
        self.dataset = dataset

    def _compute_first_frame_bbox(self, seq_id, begin_frame, side):
        """
        计算HOI4D某个seq第一帧的bbox

        Args:
            seq_id: 序列ID (例如 'C1/H1/N16/S116/s0/T1')
            begin_frame: clip的起始帧号（绝对帧号）
            side: 'left' 或 'right'

        Returns:
            (cx, cy, scale) 或 None (如果该帧该只手不存在)
        """
        # 获取相机内参
        cam_id = seq_id.split('/')[0]
        cam_intr = np.load(os.path.join(self.dataset.root,
                                        f'camera_params/{cam_id}/intrin.npy'))

        try:
            # 关键修正：pickle文件用绝对帧号命名
            # 例如：begin_frame=19 → 读取 19.pickle
            # 不是相对索引，而是绝对帧号！
            result = self.dataset._get_hand_info_for_side(
                seq_id, begin_frame, side, cam_intr  # ✅ 传 begin_frame（绝对帧号）
            )

            if result[0] is None:  # handpose is None
                return None

            _, _, _, kp_np, _ = result

            # 计算bbox (和 _build_sequence 中的逻辑一致)
            center = get_annot_center(kp_np)
            scale = get_annot_scale(kp_np, scale_factor=1.0) # 修改，用原始kp的bbx来做可见性计算

            return center[0], center[1], scale

        except Exception as e:
            print(f"[HOI4D] Error computing bbox for {seq_id}, frame {begin_frame}, side {side}: {e}")
            return None

    def find_valid_first_frame(self, seq_id, begin_frame, end_frame, min_ratio=0.3, max_search=50):
        """
        从 begin_frame 开始往后搜索，找到第一个手部可见性满足阈值的帧

        Args:
            seq_id: 序列ID
            begin_frame: 原始起始帧
            end_frame: 结束帧
            min_ratio: 可见性阈值（0-1）
            max_search: 最多往后搜索多少帧

        Returns:
            dict: {
                'valid_frame': 满足条件的帧号（None表示都不满足）,
                'offset': 相对于begin_frame的偏移量,
                'best_ratio': 找到的最大可见比例
            }
        """
        H, W = self.dataset.raw_size[1], self.dataset.raw_size[0]

        # 限制搜索范围
        search_end = min(begin_frame + max_search, end_frame + 1)

        best_frame = None
        best_ratio = 0.0

        for frame in range(begin_frame, search_end):
            # 检查这一帧的左右手
            for side in ['left', 'right']:
                bbox_info = self._compute_first_frame_bbox(seq_id, frame, side)

                if bbox_info is not None:
                    cx, cy, scale = bbox_info
                    ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')

                    if ratio > best_ratio:
                        best_ratio = ratio
                        if ratio >= min_ratio:
                            return {
                                'valid_frame': frame,
                                'offset': frame - begin_frame,
                                'best_ratio': ratio
                            }

        # 没找到满足条件的，但返回搜索到的最佳帧
        return {
            'valid_frame': None,
            'offset': None,
            'best_ratio': best_ratio
        }

    def validate_all_seqs(self, min_ratio=0.5):
        """
        检测所有seq的第一帧

        Args:
            min_ratio: bbox至少有这个比例在图像内才算valid

        Returns:
            stats: dict with keys 'total', 'valid', 'invalid'
            invalid_seqs: list of invalid seq info
        """
        import os

        stats = {'total': 0, 'valid': 0, 'invalid': 0}
        invalid_seqs = []

        # 获取图像尺寸 (HOI4D是固定的)
        H, W = self.dataset.raw_size[1], self.dataset.raw_size[0]  # raw_size是(W, H)

        for seq_id in self.dataset.seq_vlist:
            for clip_idx, (begin_frame, end_frame, clip_id) in enumerate(self.dataset.seq_vclips[seq_id]):
                stats['total'] += 1

                # 检查左右手
                has_valid_hand = False
                hand_info = {}

                for side in ['left', 'right']:
                    bbox_info = self._compute_first_frame_bbox(seq_id, begin_frame, side)

                    if bbox_info is not None:
                        cx, cy, scale = bbox_info
                        ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')
                        hand_info[side] = ratio

                        if ratio >= min_ratio:
                            has_valid_hand = True
                    else:
                        hand_info[side] = None

                if has_valid_hand:
                    stats['valid'] += 1
                else:
                    stats['invalid'] += 1
                    invalid_seqs.append({
                        'clip_id': clip_id,
                        'seq_id': seq_id,
                        'begin_frame': begin_frame,
                        'end_frame': end_frame,
                        'hand_info': hand_info
                    })

        return stats, invalid_seqs


class OAKINK1FirstFrameChecker(FirstFrameHandChecker):
    """OAKINK1 数据集的第一帧手检测"""

    def __init__(self, dataset):
        self.dataset = dataset

    def _compute_first_frame_bbox(self, seq_idx):
        """
        计算OAKINK1某个seq第一帧的bbox (只有右手)

        Returns:
            (cx, cy, scale) 或 None
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs:
            return None

        idx = dataset_idxs[0]  # 第一帧

        # 获取关键点3D
        joints_3d = self.dataset.get_joints_3d(idx)
        cam_intr = self.dataset.get_cam_intr(idx)

        # 投影到2D
        kp_np = persp_project(joints_3d, cam_intr)

        # 计算bbox
        center = get_annot_center(kp_np)
        scale = get_annot_scale(kp_np, scale_factor=1.0)

        return center[0], center[1], scale

    def _compute_frame_bbox(self, seq_idx, frame_offset):
        """
        计算OAKINK1某个seq指定帧的bbox

        Args:
            seq_idx: 序列索引
            frame_offset: 相对于序列起始的帧偏移

        Returns:
            (cx, cy, scale) 或 None
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs or frame_offset >= len(dataset_idxs):
            return None

        idx = dataset_idxs[frame_offset]

        # 获取关键点3D
        joints_3d = self.dataset.get_joints_3d(idx)
        cam_intr = self.dataset.get_cam_intr(idx)

        # 投影到2D
        kp_np = persp_project(joints_3d, cam_intr)

        # 计算bbox
        center = get_annot_center(kp_np)
        scale = get_annot_scale(kp_np, scale_factor=1.0)

        return center[0], center[1], scale

    def find_valid_first_frame(self, seq_idx, min_ratio=0.3, max_search=50):
        """
        从第一帧开始往后搜索，找到第一个手部可见性满足阈值的帧

        Args:
            seq_idx: 序列索引
            min_ratio: 可见性阈值（0-1）
            max_search: 最多往后搜索多少帧

        Returns:
            dict: {
                'valid_frame_offset': 满足条件的帧偏移（None表示都不满足）,
                'best_ratio': 找到的最大可见比例
            }
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs:
            return {'valid_frame_offset': None, 'best_ratio': 0.0}

        # 获取图像尺寸（从第一帧）
        idx = dataset_idxs[0]
        img = self.dataset.get_image(idx)
        H, W = img.shape[:2]

        # 限制搜索范围
        search_end = min(max_search, len(dataset_idxs))

        best_ratio = 0.0

        for frame_offset in range(search_end):
            bbox_info = self._compute_frame_bbox(seq_idx, frame_offset)

            if bbox_info is not None:
                cx, cy, scale = bbox_info
                ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')

                if ratio > best_ratio:
                    best_ratio = ratio
                    if ratio >= min_ratio:
                        return {
                            'valid_frame_offset': frame_offset,
                            'best_ratio': ratio
                        }

        return {
            'valid_frame_offset': None,
            'best_ratio': best_ratio
        }

    def validate_all_seqs(self, min_ratio=0.5):
        stats = {'total': 0, 'valid': 0, 'invalid': 0}
        invalid_seqs = []

        for seq_meta in self.dataset.seq_info:
            seq_idx = seq_meta['seq_idx']
            stats['total'] += 1

            # 获取图像尺寸
            dataset_idxs = self.dataset.seq2idxs[seq_idx]
            if not dataset_idxs:
                stats['invalid'] += 1
                invalid_seqs.append({'seq_idx': seq_idx, 'reason': 'no frames'})
                continue

            idx = dataset_idxs[0]
            img = self.dataset.get_image(idx)
            H, W = img.shape[:2]

            # 计算bbox
            bbox_info = self._compute_first_frame_bbox(seq_idx)

            if bbox_info is not None:
                cx, cy, scale = bbox_info
                ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')

                if ratio >= min_ratio:
                    stats['valid'] += 1
                else:
                    stats['invalid'] += 1
                    invalid_seqs.append({
                        'seq_idx': seq_idx,
                        'seq_meta': seq_meta,
                        'bbox_ratio': ratio,
                        'total_frames': len(dataset_idxs)
                    })
            else:
                stats['invalid'] += 1
                invalid_seqs.append({'seq_idx': seq_idx, 'reason': 'no bbox'})

        return stats, invalid_seqs


class OAKINK2FirstFrameChecker(FirstFrameHandChecker):
    """OAKINK2 数据集的第一帧手检测 (双手)"""

    def __init__(self, dataset):
        self.dataset = dataset

    def _compute_first_frame_bbox(self, seq_idx, hand_side):
        """
        计算OAKINK2某个seq第一帧的bbox

        Args:
            seq_idx: 序列索引
            hand_side: 'lh' 或 'rh'

        Returns:
            (cx, cy, scale) 或 None
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs:
            return None

        idx = dataset_idxs[0]
        seq_token, cam_name, frame_id = self.dataset.paired_split_tuple_list[idx]
        cam_intr = self.dataset.get_cam_intr(idx)

        # 从H5读取关键点
        with self.dataset.h5_handle as h5f:
            h5_group_name = f"{seq_token}++{cam_name}++{hand_side}"

            # 确定offset
            offset = self.dataset._determine_offset(h5f, h5_group_name, frame_id)

            # 读取关键点3D
            kp3d = np.array(h5f[h5_group_name]['j'][offset], dtype=np.float32)  # (21, 3)

            # 投影到2D
            kp_np = persp_project(kp3d, cam_intr)

            # 计算bbox
            center = get_annot_center(kp_np)
            scale = get_annot_scale(kp_np, scale_factor=1.0)

            return center[0], center[1], scale

    def _compute_frame_bbox(self, seq_idx, frame_offset, hand_side):
        """
        计算OAKINK2某个seq指定帧的bbox

        Args:
            seq_idx: 序列索引
            frame_offset: 相对于序列起始的帧偏移
            hand_side: 'lh' 或 'rh'

        Returns:
            (cx, cy, scale) 或 None
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs or frame_offset >= len(dataset_idxs):
            return None

        idx = dataset_idxs[frame_offset]
        seq_token, cam_name, frame_id = self.dataset.paired_split_tuple_list[idx]
        cam_intr = self.dataset.get_cam_intr(idx)

        # 从H5读取关键点
        try:
            with self.dataset.h5_handle as h5f:
                h5_group_name = f"{seq_token}++{cam_name}++{hand_side}"

                # 确定offset
                offset = self.dataset._determine_offset(h5f, h5_group_name, frame_id)

                # 读取关键点3D
                kp3d = np.array(h5f[h5_group_name]['j'][offset], dtype=np.float32)

                # 投影到2D
                kp_np = persp_project(kp3d, cam_intr)

                # 计算bbox
                center = get_annot_center(kp_np)
                scale = get_annot_scale(kp_np, scale_factor=1.0)

                return center[0], center[1], scale
        except:
            return None

    def find_valid_first_frame(self, seq_idx, min_ratio=0.3, max_search=50):
        """
        从第一帧开始往后搜索，找到第一个手部可见性满足阈值的帧

        Args:
            seq_idx: 序列索引
            min_ratio: 可见性阈值（0-1）
            max_search: 最多往后搜索多少帧

        Returns:
            dict: {
                'valid_frame_offset': 满足条件的帧偏移（None表示都不满足）,
                'best_ratio': 找到的最大可见比例
            }
        """
        dataset_idxs = self.dataset.seq2idxs[seq_idx]
        if not dataset_idxs:
            return {'valid_frame_offset': None, 'best_ratio': 0.0}

        # 获取图像尺寸（从第一帧）
        idx = dataset_idxs[0]
        img = self.dataset.get_image(idx)
        H, W = img.shape[:2]

        # 限制搜索范围
        search_end = min(max_search, len(dataset_idxs))

        best_ratio = 0.0

        for frame_offset in range(search_end):
            # 检查左右手
            for hand_side in ['lh', 'rh']:
                bbox_info = self._compute_frame_bbox(seq_idx, frame_offset, hand_side)

                if bbox_info is not None:
                    cx, cy, scale = bbox_info
                    ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')

                    if ratio > best_ratio:
                        best_ratio = ratio
                        if ratio >= min_ratio:
                            return {
                                'valid_frame_offset': frame_offset,
                                'best_ratio': ratio
                            }

        return {
            'valid_frame_offset': None,
            'best_ratio': best_ratio
        }

    def validate_all_seqs(self, min_ratio=0.5):
        stats = {'total': 0, 'valid': 0, 'invalid': 0}
        invalid_seqs = []

        for seq_meta in self.dataset.seq_info:
            seq_idx = seq_meta['seq_idx']
            stats['total'] += 1

            # 获取图像尺寸
            dataset_idxs = self.dataset.seq2idxs[seq_idx]
            if not dataset_idxs:
                stats['invalid'] += 1
                invalid_seqs.append({'seq_idx': seq_idx, 'reason': 'no frames'})
                continue

            idx = dataset_idxs[0]
            img = self.dataset.get_image(idx)
            H, W = img.shape[:2]

            # 检查左右手
            has_valid_hand = False
            hand_info = {}

            for hand_side in ['lh', 'rh']:
                try:
                    bbox_info = self._compute_first_frame_bbox(seq_idx, hand_side)

                    if bbox_info is not None:
                        cx, cy, scale = bbox_info
                        ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')
                        hand_info[hand_side] = ratio

                        if ratio >= min_ratio:
                            has_valid_hand = True
                    else:
                        hand_info[hand_side] = None
                except Exception as e:
                    hand_info[hand_side] = f"error: {str(e)}"

            if has_valid_hand:
                stats['valid'] += 1
            else:
                stats['invalid'] += 1
                invalid_seqs.append({
                    'seq_idx': seq_idx,
                    'seq_meta': seq_meta,
                    'hand_info': hand_info,
                    'total_frames': len(dataset_idxs)
                })

        return stats, invalid_seqs


class TACOFirstFrameChecker(FirstFrameHandChecker):
    """TACO 数据集的第一帧手检测 (双手)"""

    def __init__(self, dataset):
        self.dataset = dataset

    def _compute_first_frame_bbox(self, seq_idx, side):
        """
        计算TACO某个seq第一帧的bbox

        Args:
            side: 'left' 或 'right'
        """
        dataset_idxs = self.dataset.seq_info[seq_idx]['frame_idxs']
        if not dataset_idxs:
            return None

        idx = dataset_idxs[0]
        annot = self.dataset.annotations[idx]
        cam_intr = self.dataset.get_cam_intr(idx)
        cam_extr = annot['cam_extr']
        cam_extr_rot = torch.from_numpy(cam_extr[:3, :3]).float()

        # 获取mano参数
        if side == 'left':
            handpose = torch.as_tensor(annot['hand_pose_l'], dtype=torch.float32)
            handshape = torch.as_tensor(annot['hand_shape_l'], dtype=torch.float32)
            handtrans_w = annot['hand_trans_l']
            manolayer = self.dataset.mano_layer_left
        else:
            handpose = torch.as_tensor(annot['hand_pose_r'], dtype=torch.float32)
            handshape = torch.as_tensor(annot['hand_shape_r'], dtype=torch.float32)
            handtrans_w = annot['hand_trans_r']
            manolayer = self.dataset.mano_layer_right

        # 按照父类 taco_hho.py 的逻辑：
        # 1. 转换 global_orient 到相机坐标系
        go_w = handpose[:3]
        pose_w = handpose[3:]

        global_orient_mat = aa_to_rotmat(go_w.unsqueeze(0)).squeeze(0)
        global_orient_mat_c = torch.matmul(cam_extr_rot, global_orient_mat)
        global_orient_c = rotmat_to_aa(global_orient_mat_c.unsqueeze(0)).squeeze(0)

        # 2. 用相机坐标系的参数做 MANO 前向传播
        theta_c = torch.cat([global_orient_c, pose_w])
        hand = manolayer(theta_c[None], handshape[None])

        # 3. 转换 trans 到相机坐标系
        trans_world = handtrans_w[np.newaxis, :]
        trans_cam = SE3_transform(trans_world, cam_extr).squeeze(0)

        # 4. 计算 final_trans（减去 MANO root offset）
        mano_root_offset = hand.joints[0, 0].numpy()
        final_trans = trans_cam - mano_root_offset

        # 5. 投影到2D
        joints_cam = hand.joints[0].numpy() + final_trans
        kp_np = persp_project(joints_cam, cam_intr)

        # 计算bbox
        center = get_annot_center(kp_np)
        scale = get_annot_scale(kp_np, scale_factor=1.0)

        return center[0], center[1], scale

    def _compute_frame_bbox(self, seq_idx, frame_offset, side):
        """
        计算TACO某个seq指定帧的bbox

        Args:
            seq_idx: 序列索引
            frame_offset: 相对于序列起始的帧偏移
            side: 'left' 或 'right'

        Returns:
            (cx, cy, scale) 或 None
        """
        dataset_idxs = self.dataset.seq_info[seq_idx]['frame_idxs']
        if not dataset_idxs or frame_offset >= len(dataset_idxs):
            return None

        idx = dataset_idxs[frame_offset]
        annot = self.dataset.annotations[idx]
        cam_intr = self.dataset.get_cam_intr(idx)
        cam_extr = annot['cam_extr']
        cam_extr_rot = torch.from_numpy(cam_extr[:3, :3]).float()

        # 获取mano参数
        if side == 'left':
            handpose = torch.as_tensor(annot['hand_pose_l'], dtype=torch.float32)
            handshape = torch.as_tensor(annot['hand_shape_l'], dtype=torch.float32)
            handtrans_w = annot['hand_trans_l']
            manolayer = self.dataset.mano_layer_left
        else:
            handpose = torch.as_tensor(annot['hand_pose_r'], dtype=torch.float32)
            handshape = torch.as_tensor(annot['hand_shape_r'], dtype=torch.float32)
            handtrans_w = annot['hand_trans_r']
            manolayer = self.dataset.mano_layer_right

        # 按照 _compute_first_frame_bbox 的逻辑：
        # 1. 转换 global_orient 到相机坐标系
        go_w = handpose[:3]
        pose_w = handpose[3:]

        global_orient_mat = aa_to_rotmat(go_w.unsqueeze(0)).squeeze(0)
        global_orient_mat_c = torch.matmul(cam_extr_rot, global_orient_mat)
        global_orient_c = rotmat_to_aa(global_orient_mat_c.unsqueeze(0)).squeeze(0)

        # 2. 用相机坐标系的参数做 MANO 前向传播
        theta_c = torch.cat([global_orient_c, pose_w])
        hand = manolayer(theta_c[None], handshape[None])

        # 3. 转换 trans 到相机坐标系
        trans_world = handtrans_w[np.newaxis, :]
        trans_cam = SE3_transform(trans_world, cam_extr).squeeze(0)

        # 4. 计算 final_trans（减去 MANO root offset）
        mano_root_offset = hand.joints[0, 0].numpy()
        final_trans = trans_cam - mano_root_offset

        # 5. 投影到2D
        joints_cam = hand.joints[0].numpy() + final_trans
        kp_np = persp_project(joints_cam, cam_intr)

        # 计算bbox
        center = get_annot_center(kp_np)
        scale = get_annot_scale(kp_np, scale_factor=1.0)

        return center[0], center[1], scale

    def find_valid_first_frame(self, seq_idx, min_ratio=0.3, max_search=50):
        """
        从第一帧开始往后搜索，找到第一个手部可见性满足阈值的帧

        Args:
            seq_idx: 序列索引
            min_ratio: 可见性阈值（0-1）
            max_search: 最多往后搜索多少帧

        Returns:
            dict: {
                'valid_frame_offset': 满足条件的帧偏移（None表示都不满足）,
                'best_ratio': 找到的最大可见比例
            }
        """
        dataset_idxs = self.dataset.seq_info[seq_idx]['frame_idxs']
        if not dataset_idxs:
            return {'valid_frame_offset': None, 'best_ratio': 0.0}

        # 获取图像尺寸（从第一帧）
        idx = dataset_idxs[0]
        img = self.dataset.get_image(idx)
        H, W = img.shape[:2]

        # 限制搜索范围
        search_end = min(max_search, len(dataset_idxs))

        best_ratio = 0.0

        for frame_offset in range(search_end):
            # 检查左右手
            for side in ['left', 'right']:
                try:
                    bbox_info = self._compute_frame_bbox(seq_idx, frame_offset, side)

                    if bbox_info is not None:
                        cx, cy, scale = bbox_info
                        ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')

                        if ratio > best_ratio:
                            best_ratio = ratio
                            if ratio >= min_ratio:
                                return {
                                    'valid_frame_offset': frame_offset,
                                    'best_ratio': ratio
                                }
                except:
                    continue

        return {
            'valid_frame_offset': None,
            'best_ratio': best_ratio
        }

    def validate_all_seqs(self, min_ratio=0.5):
        stats = {'total': 0, 'valid': 0, 'invalid': 0}
        invalid_seqs = []

        for seq_info in self.dataset.seq_info:
            seq_idx = seq_info['seq_idx']
            stats['total'] += 1

            # 获取图像尺寸
            dataset_idxs = seq_info['frame_idxs']
            if not dataset_idxs:
                stats['invalid'] += 1
                invalid_seqs.append({'seq_idx': seq_idx, 'reason': 'no frames'})
                continue

            idx = dataset_idxs[0]
            img = self.dataset.get_image(idx)
            H, W = img.shape[:2]

            # 检查左右手
            has_valid_hand = False
            hand_info = {}

            for side in ['left', 'right']:
                try:
                    bbox_info = self._compute_first_frame_bbox(seq_idx, side)

                    if bbox_info is not None:
                        cx, cy, scale = bbox_info
                        ratio = self.compute_bbox_inside_ratio(cx, cy, scale, H, W, method='iou')
                        hand_info[side] = ratio

                        if ratio >= min_ratio:
                            has_valid_hand = True
                    else:
                        hand_info[side] = None
                except Exception as e:
                    hand_info[side] = f"error: {str(e)}"

            if has_valid_hand:
                stats['valid'] += 1
            else:
                stats['invalid'] += 1
                invalid_seqs.append({
                    'seq_idx': seq_idx,
                    'seq_info': seq_info,
                    'hand_info': hand_info,
                    'total_frames': len(dataset_idxs)
                })

        return stats, invalid_seqs


# OAKINK2CLIP 可以复用 OAKINK2FirstFrameChecker


def add_checker_to_dataset(dataset):
    """
    工厂函数：根据数据集类型返回对应的Checker

    Usage:
        checker = add_checker_to_dataset(dataset)
        stats, invalid_seqs = checker.validate_all_seqs(min_ratio=0.5)
        checker.print_statistics(stats, invalid_seqs, dataset_name=dataset.name)
    """
    dataset_name = dataset.__class__.__name__

    if 'HOI4D' in dataset_name:
        return HOI4DFirstFrameChecker(dataset)
    elif 'OAKINK1' in dataset_name:
        return OAKINK1FirstFrameChecker(dataset)
    elif 'OAKINK2' in dataset_name:  # 包括 OAKINK2CLIP
        return OAKINK2FirstFrameChecker(dataset)
    elif 'TACO' in dataset_name:
        return TACOFirstFrameChecker(dataset)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_name}")
