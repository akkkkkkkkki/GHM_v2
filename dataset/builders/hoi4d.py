import os
import pickle
import json
import torch
import dashscope
import cv2
from collections import defaultdict
import numpy as np

import nvdiffrast.torch as dr

from third_party.HandInfra.lib.utils.transform import persp_project, get_annot_center, get_annot_scale
from .utils import (get_R_c2gv, get_c_rootparam, compute_cam_angvel, compute_cam_tvel, normalize_T_w2c,
                    invert_se3_batch, get_valid_mask, depth2xyz)
from .align_utils import align_depth_to_mesh

from third_party.HandInfra.lib.datasets.hoi4d import HOI4DSingleHand
from third_party.HandInfra.lib.utils.etqdm import etqdm

system_prompt = """
            # Role
            你是一个精通计算机视觉和自然语言处理的标注专家。你的任务是将一段“人手操作物体的动作序列”和“物体视觉信息”转化为一句自然、流畅、精确的中文描述。

            # Input Data
            1. **Image:** (模型将读取输入的图片)
            2. **Object Class:** 物体类别
            3. **Hand:** 操作手 (Left/Right/Both)
            4. **Action Sequence:** 动作标签及其置信度序列 (例如: Reachout, Grasp, Pickup, Putdown...)

            # Constraints & Rules (至关重要)
            1. **Output Format:** 仅输出最终的描述句子，不要输出任何推理过程，保持在 100 字以内。
            2. **Visual Description:** 结合图片，详细描述物体的外观（颜色、材质、形状）。**仅在句子中第一次提到该物体时**，在物体名称后紧跟外观描述，并在描述后添加坐标占位符 `<x,y>`。
            3. **Action Merging (动作融合):**
            - 不要机械翻译每个标签。
            - 将连续的 `Reachout` -> `Grasp` -> `Pickup` 描述为“伸向并抓起”或“拿起”。
            - 将 `Putdown` -> `Stop` 描述为“放下”。
            - 忽略 `Rest` (静止) 状态，除非它是唯一的动作。
            - 如果动作重复（如拿起又放下，再拿起），请用流畅的语言描述整个过程（如“连续两次拿起并放下”），避免啰嗦。
            4. **No Hallucination:** 不要猜测图片中看不清的细节（如不要瞎编“放置在桌子上”，除非图片里明确有桌子）。不要评价操作者的意图。
            
            ### 必须遵守的输出规则（Critical Rules）

            **规则一：坐标占位符 `<x,y>` 的绝对位置**
            这是最重要的规则。你必须在描述中**第一次**提到该物体，并完成对其外观的形容词修饰后，**紧接着**插入 `<x,y>`。
            - **错误示范 1 (禁止填入真实数值):** ...抓起一个白色的碗<888,999>...
            - **错误示范 2 (禁止放在句尾):** ...抓起一个白色的碗，把它放下。碗的坐标是<x,y>。
            - **错误示范 3 (禁止增加文字):** ...抓起一个白色的碗，它位于<x,y>...
            - **正确示范 (必须这样写):** 右手伸向并抓起一个光滑的圆形白色瓷碗<x,y>，随后...

            **规则二：动作的自然融合与去重**
            - 不要像机器人一样罗列标签。将 `Reachout -> Grasp -> Pickup` 融合成自然的表述，如“伸向并抓起”或“直接拿起”。
            - 忽略 `rest` 和最后的 `Stop`。

            **规则三：视觉描述的准确性**
            - 结合图片（假设你能看到），使用具体的形容词（颜色、材质、形状）修饰物体。
            - **严禁幻觉：** 不要编造图片中不存在的环境信息（比如不要写“放在桌子上”、“放在椅子上”，除非你的任务非常确定背景很重要，否则尽量只描述物体本身和手的交互）。
            
            # Current Task
                """


class HOI4D(HOI4DSingleHand):

    def __init__(self, cfg, export_packages: bool = False):
        super().__init__(cfg)
        self.extra_root = "/mnt/archive/users/qiuyang/gen_hand/extra"
        self.depth_root = "/mnt/archive/datasets/HOI4D/decode"

        self.export_packages = export_packages
        self.export_root = os.path.join(
            "/mnt/archive/users/qiuyang/gen_hand/packages",
            "hoi4d",
            str(self.data_split),
        )
        # 如果中途打断再次运行，希望能跳过已经导出的 pt
        self.resume_export = True
        if self.export_packages:
            os.makedirs(self.export_root, exist_ok=True)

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
        self.clip_cache_idtf = f"{self.cache_identifier}_clips"
        self.clip_cache_path = os.path.join("common", "cache", self.name, f"{self.clip_cache_idtf}.pkl")
        os.makedirs(os.path.dirname(self.clip_cache_path), exist_ok=True)

        if True:
            if os.path.exists(self.clip_cache_path):
                # 加载已有缓存（已经是调整后的数据）
                with open(self.clip_cache_path, 'rb') as f:
                    tmp = pickle.load(f)
                    self.seq_frame2idx = tmp['seq_frame2idx']
                    self.seq_vclips = tmp['seq_vclips']
                    self.seq_vlist = tmp['seq_vclips'].keys()
            else:
                # 1. 先按 seq 聚合所有"有效帧"（已经通过 _load_annots 过滤）
                frames_per_seq = defaultdict(list)
                for seq, frame_idx, _ in self.seq_indices:
                    frames_per_seq[seq].append(frame_idx)

                # 2. 在每个 seq 内按 frame_idx 连续性重新切 clip，
                #    生成的结构与 self.seq_clip 一致：seq_id -> [(start_f, end_f, clip_id), ...]
                seq_vclips = {}
                for seq, frame_list in frames_per_seq.items():
                    if not frame_list:
                        continue

                    frame_list = sorted(set(frame_list))
                    clips = []

                    start = prev = frame_list[0]
                    clip_id = 0
                    for f in frame_list[1:]:
                        if f == prev + 1:
                            prev = f
                        else:
                            clips.append((start, prev, f"{seq}_validclip_{clip_id}"))
                            clip_id += 1
                            start = prev = f

                    clips.append((start, prev, f"{seq}_validclip_{clip_id}"))
                    seq_vclips[seq] = clips

                self.seq_vclips = seq_vclips
                self.seq_vlist = seq_vclips.keys()
                self.seq_frame2idx = {(seq, frame_idx): idx for idx, (seq, frame_idx, _) in enumerate(self.seq_indices)}

                self._adjust_clips_first_frame(min_ratio=1.0, max_search=50)

                # 保存调整后的缓存
                tmp = {'seq_vclips': self.seq_vclips, 'seq_frame2idx': self.seq_frame2idx}
                with open(self.clip_cache_path, 'wb') as f:
                    pickle.dump(tmp, f)

    def _load_seq_events(self, seq_id):
        """
        读一个 seq 的 color.json，并算 fps。
        在 _build_annot_info 和 _annotate_text 中复用。
        """
        if not hasattr(self, "_seq_action_cache"):
            self._seq_action_cache = {}

        seq_action_cache = self._seq_action_cache

        if seq_id in seq_action_cache:
            return seq_action_cache[seq_id]

        action_path = os.path.join(self.annotations_root, seq_id, "action", "color.json")
        if not os.path.exists(action_path):
            seq_action_cache[seq_id] = None
            return None

        with open(action_path, "r") as f:
            data = json.load(f)

        duration = float(data.get("info", {}).get("duration", 0.0))
        events = data.get("events", [])

        # 用解码后的帧数估算 fps
        frame_dir = os.path.join(self.decoded_frames_root, seq_id, "align_rgb")
        if os.path.isdir(frame_dir):
            num_frames = len([fn for fn in os.listdir(frame_dir) if fn.endswith(".jpg")])
        else:
            num_frames = 0
        fps = num_frames / duration if duration > 0 and num_frames > 0 else 30.0

        seq_action_cache[seq_id] = {
            "fps":
                fps,
            "events": [{
                "event": e.get("event", ""),
                "start": float(e.get("startTime", 0.0)),
                "end": float(e.get("endTime", 0.0)),
            } for e in events],
        }
        return seq_action_cache[seq_id]

    def _get_clip_actions(self, seq_id, begin_f, end_f, clip_overlap_th=0.3, event_overlap_th=0.3):
        """
        根据时间重叠给一个 clip 找 actions（可能多个）
        返回列表，已经按事件发生时间排序，并带上重叠比例。
        在 _build_annot_info 和 _annotate_text 中复用。
        """
        seq_info = self._load_seq_events(seq_id)
        if not seq_info:
            return []

        fps = seq_info["fps"]
        clip_start = begin_f / fps
        clip_end = (end_f + 1) / fps  # +1: 覆盖到最后一帧
        clip_len = clip_end - clip_start

        actions = []
        for ev in seq_info["events"]:
            ev_start, ev_end = ev["start"], ev["end"]
            overlap = max(0.0, min(clip_end, ev_end) - max(clip_start, ev_start))
            if overlap <= 0:
                continue

            ev_len = max(ev_end - ev_start, 1e-6)
            ratio_clip = overlap / clip_len if clip_len > 0 else 0.0
            ratio_event = overlap / ev_len

            if ratio_clip >= clip_overlap_th or ratio_event >= event_overlap_th:
                actions.append({
                    "event": ev["event"],
                    "start": ev_start,
                    "end": ev_end,
                    "duration": overlap,
                    "count_pct": ratio_clip,
                    "cover_pct": ratio_event,
                })

        actions.sort(key=lambda x: x["start"])
        return actions

    def _adjust_clips_first_frame(self, min_ratio=0.3, max_search=50):
        """
        调整每个clip的起始帧，确保第一帧手部可见性满足阈值
        在 _build_cache() 中调用，只在新建缓存时执行

        Args:
            min_ratio: 手部可见性阈值（0-1）
            max_search: 最多往后搜索多少帧
        """
        from .check_first_frame_hand import HOI4DFirstFrameChecker

        checker = HOI4DFirstFrameChecker(self)

        print(f"\n{'='*70}")
        print(f"[{self.name}] 调整第一帧手部可见性")
        print(f"{'='*70}")
        print(f"阈值: {min_ratio*100:.0f}%, 最大搜索: {max_search} 帧")

        adjusted_count = 0
        removed_count = 0
        original_clip_count = sum(len(clips) for clips in self.seq_vclips.values())

        # 调整每个序列的clips
        new_seq_vclips = {}
        for _, seq_id in enumerate(etqdm(self.seq_vlist, desc="Adjusting clips")):
            new_clips = []
            for begin_frame, end_frame, clip_id in self.seq_vclips[seq_id]:
                # 搜索满足条件的第一帧
                result = checker.find_valid_first_frame(seq_id,
                                                        begin_frame,
                                                        end_frame,
                                                        min_ratio=min_ratio,
                                                        max_search=max_search)

                if result['valid_frame'] is not None:
                    new_begin = result['valid_frame']
                    if new_begin != begin_frame:
                        adjusted_count += 1
                    new_clips.append((new_begin, end_frame, clip_id))
                else:
                    # 没找到有效帧，移除这个clip
                    removed_count += 1

            if new_clips:
                new_seq_vclips[seq_id] = new_clips

        # 更新 seq_vclips 和 seq_vlist
        self.seq_vclips = new_seq_vclips
        self.seq_vlist = list(new_seq_vclips.keys())

        final_clip_count = sum(len(clips) for clips in self.seq_vclips.values())

        print(f"原始clips: {original_clip_count}")
        print(f"调整后的clips: {adjusted_count}")
        print(f"移除的clips: {removed_count}")
        print(f"保留的clips: {final_clip_count}")
        print(f"{'='*70}\n")

    def _build_sequence(self):
        """
        self.seq_list:字符串列表，seq ID
        self.seq_clip：字典，seq id -> [(start_frame, end_frame, clip_id), ...]，保存一个 sequence 按连续帧切成的若干 clip。
        self.frame_to_clip：字典，key 为 (seq id, frame_idx)，value 为对应的 clip_id。
        self.seq_indices：list，（seq_id, frame idx, hand side)

        这个函数先把所有clip数据集合成到一个list里。到时候get item就直接访问这个list TODO
        命名约定：
        - idx就是指单个get的数据集下标
        """
        self.sequences = []
        self.seq_id = []
        counter = 0  # 用于导出 pt 的全局下标

        for i_seq, seq_id in enumerate(self.seq_vlist):
            cam_id = seq_id.split('/')[0]
            cam_intr = np.load(os.path.join(self.root, 'camera_params/%s/intrin.npy' % cam_id))
            for i_clip, item in enumerate(self.seq_vclips[seq_id]):

                self.seq_id.append(item[2])  # clip id

                begin_frame = item[0]
                end_frame = item[1]
                length = end_frame - begin_frame + 1
                if length < self.min_motion_frames:  # 太短不要
                    continue

                # 如果已经为当前 counter 导出了 pt 文件，并且允许 resume，则跳过重算
                save_path = None
                if self.export_packages:
                    save_path = os.path.join(self.export_root, f"seq_{counter}.pt")
                    if getattr(self, "resume_export", False) and os.path.exists(save_path):
                        print(f"hoi4d: skip existing {counter}")
                        counter += 1
                        continue

                handside = self._detect_clip_hands(seq_id, begin_frame, end_frame)  # 如果这个clip里面只要出现了双手就会是双手
                meta = {
                    "seq_id": (i_seq, seq_id),
                    "dataset_id": "hoi4d",
                    "length": length,
                    "clip_id": (i_clip, item[2]),
                    "hand_side": handside
                }
                mask_info = {
                    "valid": True,
                    "bbx_xys": True,
                    "spv_incam_only": False,
                    "has_text": False,  # TODO 因为还没有把text标进去
                    "has_img_mask": get_valid_mask(length, length),
                    # "has_2d_mask": get_valid_mask(length, length),
                    # "has_cam_mask": get_valid_mask(length, length),
                }
                hand_valid_mask = torch.ones(length, 2, dtype=torch.bool)

                # rgb_frames = []
                coor_list = []
                gravity_vec = torch.tensor([0, -1, 0], dtype=torch.float32)

                F, S = length, 2
                pose_c = torch.zeros(F, S, 45, dtype=torch.float32)  # 你原来的 mano_c[side]["pose"]
                shape_c = torch.zeros(F, S, 10, dtype=torch.float32)  # mano_c[side]["shape"]
                go_c = torch.zeros(F, S, 3, dtype=torch.float32)  # mano_c[side]["global_orient"]
                transl_c = torch.zeros(F, S, 3, dtype=torch.float32)  # mano_c[side]["transl"]

                pose_w = torch.zeros(F, S, 45, dtype=torch.float32)  # mano_w[side]["pose"]
                shape_w = torch.zeros(F, S, 10, dtype=torch.float32)  # mano_w[side]["shape"]
                go_w = torch.zeros(F, S, 3, dtype=torch.float32)  # mano_w[side]["global_orient"]
                transl_w = torch.zeros(F, S, 3, dtype=torch.float32)  # mano_w[side]["transl"]

                bbx = torch.zeros(F, S, 3, dtype=torch.float32)  # (F, 2, 3)
                kp2d = torch.zeros(F, S, 21, 2, dtype=torch.float32)  # (F, 2, 21, 2)

                T_w2c = torch.zeros(F, 4, 4, dtype=torch.float32)  # 每帧一个 4x4

                first_img = torch.as_tensor(self.get_image(self.seq_frame2idx[(seq_id, begin_frame)]), dtype=torch.uint8)
                """
                改了读取mask的接口，返回的maks是有手和物的
                ps：debug看了一下怎么还会有好几个物体？还是是两只手。。。。
                """

                # hand_label, obj_label = infer_labels(self.seq_frame2idx[(seq_id, begin_frame)]) # >> Hand label 是75

                hand_missing = {"left": [], "right": []}  # bug：应该在for外面init
                for i in range(length):
                    idx = self.seq_frame2idx[(seq_id, i + begin_frame)]

                    T_c2w = torch.as_tensor(self.get_extr_cam_world(idx), dtype=torch.float32)
                    T_w2c_ = invert_se3_batch(T_c2w[None])
                    for s_idx, side in enumerate(['left', 'right']):
                        # handpose, handtrans, handshape, hand_side = self._hoi4d_get_hand_info(idx) #之前的写法
                        handpose, handtrans, handshape, kp_np, offset = self._get_hand_info_for_side(
                            seq_id, i + begin_frame, side, cam_intr)  # 修复：传绝对帧号 i + begin_frame
                        if handpose is None:  # Q: 是否填入不是0，是一个learnable的量呢？
                            # padding 因为已经提前置零了
                            hand_missing[side].append(i)
                            continue

                        handpose_t = torch.as_tensor(handpose, dtype=torch.float32)  # (48,)
                        handtrans_t = torch.as_tensor(handtrans, dtype=torch.float32)  # (3,)
                        handshape_t = torch.as_tensor(handshape, dtype=torch.float32)  # (10,)

                        go_c[i, s_idx] = handpose_t[:3]  # global_orient
                        pose_c[i, s_idx] = handpose_t[3:]  # 45-d pose
                        shape_c[i, s_idx] = handshape_t
                        """====== mano world transl 转换 ======"""
                        global_orient_w, trans_w = get_c_rootparam(  # 把w转c 当成 c转w用的
                            go_c[i, s_idx][None],
                            handtrans_t[None],
                            T_c2w[None],
                            offset,
                        )
                        go_w[i, s_idx] = global_orient_w[0]

                        pose_w[i, s_idx] = pose_c[i, s_idx]
                        shape_w[i, s_idx] = shape_c[i, s_idx]

                        transl_c[i, s_idx] = handtrans_t
                        transl_w[i, s_idx] = trans_w[0]
                        """ 和side 有关的2d condition"""
                        center = get_annot_center(kp_np)
                        scale = get_annot_scale(kp_np, scale_factor=1.5)  # 进行了expand
                        bbx[i, s_idx] = torch.tensor([center[0], center[1], float(scale)], dtype=torch.float32)
                        kp2d[i, s_idx] = torch.as_tensor(kp_np, dtype=torch.float32)
                    """===== side-free 2d condition ===="""
                    # img = torch.as_tensor(self.get_image(idx), dtype=torch.uint8)
                    """====剩下的组装成list==="""
                    # rgb_frames.append(img)
                    T_w2c[i] = T_w2c_[0]
                """ ======= stack后计算cam angvel, cam tvel 等coordinate相关==="""
                normed_T_w2c = normalize_T_w2c(T_w2c)
                cam_angvel = compute_cam_angvel(normed_T_w2c[:, :3, :3])  # (F, 6)  slightly different from WHAM
                cam_tvel = compute_cam_tvel(normed_T_w2c[:, :3, 3])  # (F, 3)
                R_c2gv = get_R_c2gv(T_w2c[..., :3, :3], axis_gravity_in_w=gravity_vec)
                """=====把上面循环得到的hand missing转成真正的对这个clip的mask"""
                for s_idx, side in enumerate(['left', 'right']):
                    for f in hand_missing[side]:
                        if 0 <= f < length:
                            hand_valid_mask[f, s_idx] = False
                mask_info['hand_valid_mask'] = hand_valid_mask
                """ ======两个标注任务"""
                xy = torch.as_tensor(self.points[item[2]], dtype=torch.float32)
                coor_list.append({"obj": self._get_cat_from_seq(seq_id), "xy": xy})

                # imgseq = torch.stack(rgb_frames)
                """depth转换成xyz"""
                cam_intr = torch.as_tensor(cam_intr, dtype=torch.float32)
                ffid = self.seq_frame2idx[(seq_id, begin_frame)]  # first frame id

                # 开关：选择深度来源 "metric3d" 或 "vggt" >> hoi4d的metric depth就是原数据集里的
                depth_source = "metric3d"
                if depth_source == "metric3d":
                    ff_metric_depth = self.get_metric_depth(ffid) / 1000.0
                else:
                    ff_metric_depth = self.get_align_depth(ffid)

                ff_metric_depth = torch.as_tensor(ff_metric_depth, dtype=torch.float32)

                """===对齐深度==="""
                ff_obj_verts = self.get_obj_verts_3d(ffid)  # (N, 3)
                ff_obj_faces = self.get_obj_faces(ffid)  # (M, 3)
                ff_hand_verts = self.get_verts_3d(ffid)  # (N_hand, 3)
                ff_hand_faces = self.get_hand_faces(ffid)  # (M_hand, 3)
                ff_image = self.get_image(ffid)  # (H, W, 3)
                ff_camera_intr = cam_intr.numpy()

                ## @NOTE: align depth to mesh
                H, W = ff_metric_depth.shape

                # Scale intrinsics if depth resolution differs from original [1920, 1080]
                orig_w, orig_h = 1920, 1080
                if W != orig_w or H != orig_h:
                    scale_x = W / orig_w
                    scale_y = H / orig_h
                    ff_camera_intr = ff_camera_intr.copy()
                    ff_camera_intr[0, 0] *= scale_x  # fx
                    ff_camera_intr[1, 1] *= scale_y  # fy
                    ff_camera_intr[0, 2] *= scale_x  # cx
                    ff_camera_intr[1, 2] *= scale_y  # cy
                    print(f"[HOI4D] Scaled intrinsics from [{orig_w}, {orig_h}] to [{W}, {H}]")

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
                    # 目录结构: align_vis/{depth_source}/{dataset}/{summary|detail}/
                    summary_dir = os.path.join("align_vis", depth_source, "hoi4d", "summary")
                    detail_dir = os.path.join("align_vis", depth_source, "hoi4d", "detail")
                    os.makedirs(summary_dir, exist_ok=True)
                    os.makedirs(detail_dir, exist_ok=True)

                    clip_id_safe = item[2].replace("/", "_")
                    visualize_alignment(
                        metric_depth=ff_metric_depth.numpy(),
                        aligned_depth=align_result["aligned_depth"],
                        rendered_depth=align_result["rendered_depth"],
                        scale=align_result["scale"],
                        save_path=os.path.join(summary_dir, f"{clip_id_safe}.png"),
                        show=False,
                    )
                    # 单独可视化对齐后的深度图
                    visualize_depth_detail(
                        align_result["aligned_depth"],
                        title=f"HOI4D {clip_id_safe} Aligned Depth",
                        save_path=os.path.join(detail_dir, f"{clip_id_safe}_aligned.png"),
                        show=False,
                    )

                if not align_result["success"]:
                    self.align_failed_seqs.append({
                        "seq_id": seq_id,
                        "clip_id": item[2],
                        "ffid": ffid,
                        "error": align_result["error"],
                    })
                    print(f"[HOI4D] Alignment failed for {item[2]}: {align_result['error']}")
                    continue  # skip this clip

                aligned_depth = torch.as_tensor(align_result["aligned_depth"], dtype=torch.float32)
                xyzmap, _ = depth2xyz(aligned_depth, cam_intr, is_minimeter=False)

                if False:
                    """===== new TODO 计算第一帧的手和物体的距离"""
                    hand_pos = go_c[0]
                    obj_pose = self.get_obj_pose(self.seq_frame2idx[(seq_id, begin_frame)])
                    # distance =
                """
                =======组装clip info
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
                    "xyzmap": xyzmap,
                    'kp2d': kp2d,
                    'cam_angvel': cam_angvel,
                    'cam_tvel': cam_tvel,
                    'T_w2c': normed_T_w2c,
                    'mask': mask_info,
                }
                if self.export_packages:
                    os.makedirs(self.export_root, exist_ok=True)
                    if save_path is None:
                        save_path = os.path.join(self.export_root, f"seq_{counter}.pt")
                    torch.save(clip_info, save_path)
                    counter += 1
                    print(f"hoi4d: {counter}")
                """丑陋的截断逻辑"""
                if self.light_weight_init:
                    self.sequences.append(clip_info)
                    if len(self.sequences) >= self.light_weight_len:
                        break

            if self.light_weight_init:
                self.sequences.append(clip_info)
                if len(self.sequences) >= self.light_weight_len:
                    break

        # Save failed alignment seqs to JSON
        if self.align_failed_seqs:
            failed_path = os.path.join("common", "cache", self.name, "align_failed_hoi4d.json")
            os.makedirs(os.path.dirname(failed_path), exist_ok=True)
            with open(failed_path, "w") as f:
                json.dump(self.align_failed_seqs, f, indent=2)
            print(f"[HOI4D] Saved {len(self.align_failed_seqs)} failed alignments to {failed_path}")

    def _first_frame_mark(self):
        """
        ========for all=========
        如果是交互式标注，只执行一次即可, 每次应该都需要打开cache文件确认是否每个clip都标记过，最小单位不是是否存在cache文件
        TODO: 考虑到底需要标注哪些物体呢？
        ?利用obj mesh找中心点投影是否现实
        
        =======specific=========
        但目前的hoi4d只需要标注这一个物体。
        hoi4d也有物体mask，能直接从mask上找点
        2025年12月25日13:39:52 暂时实现了用mask取点 >> 所以最小单位是 是否存在points cache
        self.points = dict, key: clip_id, value: xy(numpy.array)

        ok，这个points要跑一段时间，在init的时候
        """

        def _get_obj_center_from_mask(idx):
            """
            从 2Dseg mask 中取物体区域（mask!=0 且 !=75）里一个尽量居中的点 (x, y)，保证在 mask 上
            """
            mask = self.get_image_mask(idx)  # (H, W)

            obj_region = (mask != 0) & (mask != 75)
            if not np.any(obj_region):
                return None

            ys, xs = np.where(obj_region)  # 所有前景像素坐标

            # 先算几何中心（浮点）
            cx = xs.mean()
            cy = ys.mean()

            # 在前景像素中找距离几何中心最近的那个像素
            d2 = (xs - cx)**2 + (ys - cy)**2
            k = np.argmin(d2)

            x_center = float(xs[k])
            y_center = float(ys[k])

            return np.array([x_center, y_center], dtype=np.float32)

        if True:
            self.points_cache_idtf = f"{self.cache_identifier}_points"
            self.points_cache_path = os.path.join("common", "cache", self.name, f"{self.points_cache_idtf}.pkl")
            os.makedirs(os.path.dirname(self.points_cache_path), exist_ok=True)

            if os.path.exists(self.points_cache_path):
                with open(self.points_cache_path, 'rb') as f:
                    tmp = pickle.load(f)
                    self.points = tmp['points']
            else:
                points = defaultdict()
                for seq_id in self.seq_vclips:
                    for clip in self.seq_vclips[seq_id]:
                        idx = self.seq_frame2idx[(seq_id, clip[0])]
                        xy = _get_obj_center_from_mask(idx)
                        xy_ratio = xy / np.array([1920, 1080])
                        if xy is None:
                            print(f"{clip[2]} has no object mask!")
                        else:
                            points[clip[2]] = xy_ratio

                self.points = points

                tmp = {'points': points}
                with open(self.points_cache_path, 'wb') as f:
                    pickle.dump(tmp, f)

    def _collect_hand_bbx_for_idx(self, dataset_idx: int) -> dict:
        """
        计算指定帧的左右手 bounding box
        返回: {"lh": [x1, y1, x2, y2], "rh": [x1, y1, x2, y2]} (像素坐标)
        """
        seq_id, frame_idx, _ = self.seq_indices[dataset_idx] # 怎么会有莫名其妙的一个类属性呢
        cam_intr = self.get_cam_intr(dataset_idx)

        result = {"lh": None, "rh": None}

        for side, key in [("left", "lh"), ("right", "rh")]:
            _, _, _, kp2d, _ = self._get_hand_info_for_side(seq_id, frame_idx, side, cam_intr)
            if kp2d is None:
                continue

            x_min, y_min = kp2d.min(axis=0)
            x_max, y_max = kp2d.max(axis=0)

            pad = 20
            result[key] = [
                float(x_min - pad), float(y_min - pad),
                float(x_max + pad), float(y_max + pad)
            ]

        return result

    def _build_annot_info(self):
        """
        保存每个 clip 的基础标注信息到 json：
        obj_name, ratio, handside, first_frame_path, seq_id
        以及构造 prompt 时需要的动作信息：
        actions, action_ratio_str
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
        for seq_id, clips in self.seq_vclips.items():
            for begin_f, end_f, clip_id in clips:
                # 对应第一帧的 dataset idx
                idx0 = self.seq_frame2idx[(seq_id, begin_f)]

                obj_name = self._get_cat_from_seq(seq_id)
                xy = self.points.get(clip_id, None)
                if xy is None:
                    continue

                ratio = xy.tolist() if hasattr(xy, "tolist") else [float(xy[0]), float(xy[1])]
                hand_side = self._detect_clip_hands(seq_id, begin_f, end_f)
                # first_frame_path = self.get_image_path(idx0)
                max_frames = 8
                selected_f_idxs = np.linspace(begin_f, end_f, max_frames, dtype=int)
                selected_idxs = [self.seq_frame2idx[(seq_id, i)] for i in selected_f_idxs]
                frame_paths = [str(self.get_image_path(i)) for i in selected_idxs]

                # clip 对应的动作信息
                actions = self._get_clip_actions(seq_id, begin_f, end_f)
                action_ratio_str = "，".join([f"{a['event']}：{a['cover_pct']:.2f}" for a in actions]) if actions else ""

                annot_info[clip_id] = {
                    "obj_name": obj_name,
                    "ratio": ratio,
                    "handside": hand_side,
                    "hand_bbx": [self._collect_hand_bbx_for_idx(i) for i in selected_idxs],
                    "frame_paths": frame_paths,
                    "seq_id": seq_id,
                    "actions": actions,
                    "action_ratio_str": action_ratio_str,
                }

        self.annot_info = annot_info
        with open(self.annot_info_path, "w") as f:
            json.dump(self.annot_info, f, ensure_ascii=False, indent=2)

    def _annotate_text(self):
        """
        调用vlm给clip打标，depends on 怎么chunk

        需要考虑：已经有clip的情况下怎么打标，hoi4d的action怎么和clip结合 >> 计算重叠率，按发生顺序排序

        self.clip_action_words[clip_id] = [event1, event2, ...]
        self.clip_action_detail[clip_id] = [
            {
                "event": str,
                "start": float,
                "end": float,
                "duration": float,
                "count_pct": float,
                "cover_pct": float,
            }, ...
        ]
        """
        self.clip_action_words = {}
        self.clip_action_detail = {}
        self.text = {}

        if True:
            self.text_cache_idtf = f"{self.cache_identifier}_text"
            self.text_cache_path = os.path.join("common", "cache", self.name, f"{self.text_cache_idtf}.pkl")
            os.makedirs(os.path.dirname(self.text_cache_path), exist_ok=True)

            if os.path.exists(self.text_cache_path):
                with open(self.text_cache_path, 'rb') as f:
                    self.text = pickle.load(f)
            else:
                for seq_id, clips in self.seq_vclips.items():
                    for begin_f, end_f, clip_id in clips:
                        """===== action word======
                        actions: list, [{dict}]
                        - event: action word
                        - duration
                        - count_pct: count percent
                        - cover_pct: cover percent
                        """
                        actions = self._get_clip_actions(seq_id, begin_f, end_f)
                        self.clip_action_detail[clip_id] = actions
                        self.clip_action_words[clip_id] = [a["event"] for a in actions]
                        """xy points"""
                        xy = self.points[clip_id]
                        """object name"""
                        obj_name = self._get_cat_from_seq(seq_id)
                        """hand side  暂定用一段里面用到的全部"""
                        hand_side = self._detect_clip_hands(seq_id, begin_f, end_f)
                        """
                        =========调用api进行标注
                        """
                        first_frame_path = self.get_image_path(self.seq_frame2idx[(seq_id, begin_f)])
                        actions = self.clip_action_detail[clip_id]
                        action_ratio_str = "，".join([f"{a['event']}：{a['cover_pct']:.2f}" for a in actions])

                        prompt = (f"物体类别：{obj_name}\n"
                                  f"物体在图像中的坐标：{xy}\n"
                                  f"操作手：{hand_side}\n"
                                  f"动作及其在片段中出现的完整程度：{action_ratio_str}\n\n"
                                  "**Please generate the description:**")

                        # 可视化 point 到对应图片上
                        if False:
                            img = cv2.imread(first_frame_path)
                            if img is not None:
                                x, y = int(xy[0]), int(xy[1])
                                cv2.circle(img, (x, y), 6, (0, 0, 255), -1)  # 画一个红点
                                # 缩小窗口，比如缩放到原来的 0.4
                                h, w = img.shape[:2]
                                scale = 0.4
                                img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
                                cv2.imshow("point_on_image", img_small)
                                cv2.waitKey(0)  # 每个 prompt 看一张图，按键继续
                                # cv2.destroyAllWindows()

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
                        self.text[clip_id] = response['output']['choices'][0]['message']['content'][0]['text']

                with open(self.text_cache_path, 'wb') as f:
                    pickle.dump(self.text, f)

    def _get_hand_info_for_side(self, seq_id, frame_idx, side, cam_intr):
        """
        build sequence使用的工具函数，用于判断组装dict的时候是否padding某只手
        """
        hand_pose_dir = os.path.join(self.root, "Hand_pose", f"handpose_{side}_hand", seq_id)
        hand_pose_path = os.path.join(hand_pose_dir, f"{frame_idx}.pickle")
        if not os.path.exists(hand_pose_path):
            return None, None, None, None, None  # 表示这一帧这一只手缺失

        with open(hand_pose_path, 'rb') as f:
            hand_data = pickle.load(f)

        if hand_data is None:
            return None, None, None, None, None

        handpose = np.array(hand_data['poseCoeff'], dtype=np.float32)
        handtrans = np.array(hand_data['trans'], dtype=np.float32)
        handshape = np.array(hand_data['beta'], dtype=np.float32)

        if side == 'right':
            manolayer = self.HOI4D_mano_right
        else:
            manolayer = self.HOI4D_mano_left

        theta = torch.FloatTensor(handpose).unsqueeze(0)
        beta = torch.FloatTensor(handshape).unsqueeze(0)

        mano_out = manolayer(theta, beta)
        joints_3d = mano_out.joints[0].numpy() + handtrans
        offset = mano_out.center_joint.view(-1)

        return handpose, handtrans, handshape, persp_project(joints_3d, cam_intr), offset

    def _detect_clip_hands(
        self,
        seq_id: str,
        begin_f: int,
        end_f: int,
    ):
        """
        内部使用的工具函数
        判断一段 clip 内用到的手，所以只要出现了两只手都会返回both
        TODO 未check
        """
        has_left, has_right = False, False

        for f_idx in range(begin_f, end_f + 1):
            left_path = os.path.join(
                self.root,
                "Hand_pose",
                "handpose_left_hand",
                seq_id,
                f"{f_idx}.pickle",
            )
            right_path = os.path.join(
                self.root,
                "Hand_pose",
                "handpose_right_hand",
                seq_id,
                f"{f_idx}.pickle",
            )

            if os.path.exists(left_path):
                has_left = True
            if os.path.exists(right_path):
                has_right = True

            if has_left and has_right:
                break

        if has_left and has_right:
            return "both"
        if has_right:
            return "right"
        if has_left:
            return "left"
        return "none"

    def get_metric_depth(self, idx):
        """对于hoi4d应该是直接在数据集里面拿depth"""
        seq, frame_idx, _ = self.seq_indices[idx]

        depth_root = self.depth_root

        depth_path = os.path.join(depth_root, seq, "align_depth", f"{frame_idx:05d}.png")
        if not os.path.exists(depth_path):
            print(f"[get_metric_depth] depth file not found: {depth_path}")
            return None

        depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        depth = depth.astype(np.float32)
        return depth

    def get_align_depth(self, idx, use_inverse=False):
        """
        读取用 VGGT 跑出来的对齐 depth

        返回:
            np.ndarray: (H, W), float32
            use_inverse: 如果VGGT输出的是disparity，设为True取倒数
        """
        seq, frame_idx, _ = self.seq_indices[idx]

        depth_root = os.path.join(self.extra_root, "HOI4D", "depth_real")

        # 优先 5 位 zero‑pad，其次不 pad，和其他 get_ 系列的写法保持一致
        depth_path = os.path.join(depth_root, seq, f"{frame_idx:05d}.npy")
        if not os.path.exists(depth_path):
            alt_path = os.path.join(depth_root, seq, f"{frame_idx}.npy")
            if os.path.exists(alt_path):
                depth_path = alt_path
            else:
                # 找不到就返回全 0 depth，防止直接报错
                print(f"[get_align_depth] depth file not found: {depth_path}")
                return np.zeros((1080, 1920), dtype=np.float32)

        depth = np.load(depth_path).astype(np.float32)

        # 如果是disparity，取倒数转成depth
        if use_inverse:
            depth = 1.0 / np.clip(depth, 1e-6, None)

        # Resize to original image size [1920, 1080] if needed
        target_w, target_h = 1920, 1080
        if depth.shape != (target_h, target_w):
            import cv2
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return depth

    def _get_bbox_center_scale_for_side(self, seq_id, frame_idx, side):
        if getattr(self, "use_full_image", False):
            center = np.array([self.raw_size[0] // 2, self.raw_size[1] // 2], dtype=np.float32)
            scale = self.raw_size[0]
            return center, scale

        joints2d = self._get_joints_2d_for_side(seq_id, frame_idx, side)
        if joints2d is None:
            center = np.array([self.raw_size[0] // 2, self.raw_size[1] // 2], dtype=np.float32)
            scale = self.raw_size[0]
            return center, scale

        center = get_annot_center(joints2d)
        scale = get_annot_scale(joints2d)
        return center, scale

    def get_seq_length_stats(self):
        """
        统计所有 clip 的长度分布。
        返回:
            dict:
                num_seqs: clip 数量
                mean: 平均长度
                min: 最短长度
                max: 最长长度
                lengths: 所有长度 list[int]
        """
        lengths = []
        for seq_id, clips in self.seq_vclips.items():
            for begin_f, end_f, _clip_id in clips:
                lengths.append(end_f - begin_f + 1)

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
