# Prev-local 相邻帧一致性监督

状态：已实现
最后更新：2026-08-20

## 动机

cam0_prev_local_delta 的 motion field 本身表示相邻帧增量，但旧 consistency 实现仍从训练窗口的 local frame 0 开始 rollout，并使用 direct prediction 的 frame 0 作为绝对 orientation 和 translation anchor。

这导致某只手只要窗口首帧没有有效图像检测，该手整个窗口都没有 consistency。对于滑窗 [30,149]，local frame 0 指 global frame 30，而不是完整序列的 global frame 0。

本 feature 将 prev-local consistency 改为相邻有效帧监督，不再要求窗口首帧有效。

## 范围

适用：

- encode_type: cam0_prev_local_delta
- go_c0_to_ci_consistency
- transl_c0_to_ci_consistency
- MANO 数据与只有 joints 的 EgoDex、SHOW3D 数据

不变：

- legacy cam0_rel_c0_vel 继续使用 frame-0 rollout，避免改变历史实验语义
- 配置权重名和日志 key 保持不变，便于比较旧实验
- frame 0 的 motion encoding 仍为 identity rotation 与 zero translation delta

## Representation

每只手的相邻 motion 定义为：

    delta_R[t] = R_root_ref[t-1]^T R_root_ref[t]

    delta_p_local[t] =
        R_root_ref[t-1]^T
        (p_root_ref[t] - p_root_ref[t-1])

ref 可以是任意固定公共坐标系。实现选择 world，因为每帧 direct camera prediction 可以独立通过该帧外参变到 world，不需要 frame 0 外参。

## Detached teacher 构造

设原始外参为：

    p_ci = R_w2ci p_w + t_w2ci

direct branch 给出相机坐标中的 root orientation 和 MANO translation：

    R_ci_hand[t]
    p_ci_hand[t]

逐帧变到 world：

    R_w_hand[t] = R_w2ci[t]^T R_ci_hand[t]

    p_w_hand[t] =
        R_w2ci[t]^T
        (p_ci_hand[t] - t_w2ci[t])

然后构造 detached pair teacher：

    teacher_delta_R[t] =
        R_w_hand[t-1]^T R_w_hand[t]

    teacher_delta_p_local[t] =
        R_w_hand[t-1]^T
        (p_w_hand[t] - p_w_hand[t-1])

所有 direct teacher tensor 在变换前 detach。

## Loss

Orientation：

    L_go[t] = 1 - cos_geodesic(
        pred_delta_R[t],
        teacher_delta_R[t]
    )

Translation：

    L_transl[t] =
        abs(
            pred_delta_p_local[t]
            - teacher_delta_p_local[t]
        )

translation error 另外以厘米记录 L2 metric。

## Pair mask

对每只手独立计算：

    pair_valid[0] = false

    pair_valid[t] =
        frame_valid[t-1]
        and frame_valid[t]
        and extrinsic_valid[t-1]
        and extrinsic_valid[t]
        and finite_teacher_and_student[t]

translation 额外要求两帧 direct translation depth 均大于 0.05 m。

为避免被 mask 的 NaN 或 Inf 污染反向传播，teacher 与外参在几何计算前做数值安全替换；监督资格仍由替换前的 finite 和 extrinsic validity 决定。

frame_valid 包含：

- hand_valid_mask
- image availability
- 实际 f_imgseq input mask
- bbox validity

行为示例：

    frame valid: [F, T, T, F, T, T]
    pair valid:  [F, F, T, F, F, T]

因此 frame 0 无效只会使 pair (0,1) 无效；只要 frame 1 和 frame 2 都有效，pair (1,2) 就能监督。中间出现一次无效帧时，只丢失跨越该帧的相邻 pair，后续连续有效 pair 自动恢复。

## 梯度流

    go pair loss
      -> pred delta_global_orient_prev
      -X-> detached direct global_orient_c teacher

    translation pair loss
      -> pred transl_delta_prev_local
      -X-> detached direct global_orient_c teacher
      -X-> detached direct transl_c teacher

pairwise translation 不再通过长序列 rollout 间接训练 rotation delta。rotation delta 由独立的 orientation pair loss 训练。

EgoDex 和 SHOW3D 不需要 MANO GT 即可参与：consistency 依赖有效 direct prediction 和可信外参，不按 has_mano 过滤。它们的 prev-local latent GT 仍保持关闭。

## 兼容性

为保持配置和 dashboard 连续性，以下名称未改：

- go_c0_to_ci_consistency
- transl_c0_to_ci_consistency
- go_c0_to_ci_consistency_loss
- transl_c0_to_ci_consistency_loss

在 prev-local 编码下，这些名称现在表示 adjacent-pair consistency；在 legacy 编码下仍表示 frame-0 rollout consistency。

pairwise loss 不提供长时间累计漂移约束。如果后续需要，可单独增加带明确名称和独立权重的 long-horizon rollout loss，不应重新混入本 feature。

## 实现位置

- model/hand_pipeline.py
  - _adjacent_pair_mask
  - _camera_to_world_transform
  - _go_prev_pair_consistency_terms
  - _transl_prev_local_pair_consistency_terms
  - compute_extra_incam_loss
- script/cam0_prev_local_delta_unittest.py

## 单卡 train-fit 实验

实验 `test_hot3d_prev_local_adjacent_consistency_1gpu_b2` 用于在单张 4090 上检查该 feature 能否拟合 HOT3D train split：

- 只保留 `recon120_ego_hot3d_hamer_v4`，不混入其他数据集或文本样本
- train 与 val 均读取同一个 HOT3D train split
- train/val 均固定使用 reassigned-v2 YOLO sidecar，不做 YOLO/GT-aug 随机切换
- 训练默认 batch size 2，验证 batch size 1；若显存不足，launcher 允许 `TRAIN_BATCH_SIZE=1`
- 训练默认跑完整 train loader；每轮验证固定取前 32 个 batch，以较低开销观察 train-split loss
- 继承生产实验的 prev-local stats、imgspan mask、loss 权重以及 regression/diffusion adjacent-pair consistency

配置与入口：

- conf/experiment/test_hot3d_prev_local_adjacent_consistency_1gpu_b2.yaml
- train_sh/train_test_hot3d_prev_local_adjacent_consistency_1gpu_b2.sh

## 验收标准

- 合成相机运动下，正确 prediction 的 orientation 与 translation pair loss 接近 0
- frame 0 外参和 teacher 无效时，后续连续有效 pair 仍可计算
- invalid gap 后的连续有效 pair 可以恢复
- direct teacher 不接收梯度
- orientation student 与 translation student 分别接收对应梯度
- legacy consistency 数学测试继续通过
- consistent/no-consistency 实验配置预检继续通过

## 变更记录

- 2026-08-20：新增单卡、HOT3D-only、train=val 的 `test_*` train-fit 实验与 launcher。
- 2026-08-20：从 frame-0 anchored rollout 改为 prev-local adjacent-pair consistency；新增相邻 mask、world teacher 变换、缺失 frame0 测试和设计文档。
