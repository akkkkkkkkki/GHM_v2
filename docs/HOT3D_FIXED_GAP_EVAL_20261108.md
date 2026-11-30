# HOT3D A/B/C 固定缺失段评测

这项补充评测检验两个问题：B 对 A 的差值衡量 span mask 训练的效果；C 对 B 的差值衡量在相同 mask 设置下加入 diffusion 训练的效果。主表重建评测继续保留，不以这项结果替代它。

## 入口和当前状态

2026-11-08 用户明确要求开始评测。**三组 50k 推理和评分均已完成**，执行任务为 `job-44622bfb-9a54-4c5b-b428-bee4df00c78b`（具身大模型专项空间，独立四张 H200，这是该分区最小规格）；A/B/C 各使用一张卡并行。先前 H100 任务 `job-32f7584b-2d27-4fc0-84dc-7751903a50c4` 因资源不足排队，已停止，不能重新提交成重复评测。

平台入口为默认输出目录中的 `launch_eval.py`；执行状态见 `launch_status.json`，控制台同时输出 `eval_A.log` / `eval_B.log` / `eval_C.log`。实际结果位于 `evaluation_50k_global_inputs/step00050000/`，三组完成后生成 `comparison.json`。原检测特征通过软链接依赖 robot-body 挂载，现将 140 个输入文件复制到默认输出目录的 `input_frontend`，SHA256 校验记录于 `input_copy_audit.json`；新旧 manifest 的筛选、缺口、有效帧完全相同。现有训练不增加评测负载，不要重复启动同一组。

平台显示 `job_failed` 的原因是最后 Markdown 中的长破折号不能写入 ASCII locale；失败前所有预测、逐序列 JSON、三组 metrics.json 均已完成。已将 Markdown 写入显式设为 UTF-8，CPU `--summarize-only` 在 `LC_ALL=C PYTHONUTF8=0` 下成功恢复报告，没有重跑 GPU。`completion_audit.json` 已核对每组 63 序列、945 条评分、各缺失长度 105 个样例，以及完全一致的样例与推理代码身份。

## 已完成的 50k 结果

下表仅为人为缺失段的绝对 MPJPE，单位 mm；使用下文说明的 C0 平移解码，不能与主表检测框解码混用。

| 缺失帧数 | A regression，无 span | B regression，有 span | C dual，有 span |
|---:|---:|---:|---:|
| 15 | 69.879 | 70.430 | 71.150 |
| 30 | 101.883 | 80.333 | 83.635 |
| 60 | 141.658 | 91.349 | 94.927 |

B 相比 A 在 30/60 帧缺口明显降低绝对误差；15 帧没有收益。C 相比 B 在绝对 MPJPE 上没有进一步改善，60 帧 PA-MPJPE 为 9.654 vs 9.761 mm，只能描述该指标的小幅差异。结论限定为 HOT3D-only、50k、当前固定缺口协议；不能据此声称联合 diffusion 训练全面改善补全。

## 运行入口

```bash
bash /inspire/hdd/global_user/ky26130/gen_hand/script/1108_hot3d_fixed_gap_ablation.sh
```

默认使用当前 H100 训练的三个 **50k optimizer-step** 固定 checkpoint，在一张可见 GPU 上依次评测 A/B/C。模型之间释放显存，不启动训练、不下载模型、不重新跑 YOLO/HaMeR。应在分配给评测的 GPU 上启动；当前训练任务不会自动增加这个评测负载。

```bash
# 仅 CPU 检查输入、checkpoint header 和训练配置，不加载网络
bash script/1108_hot3d_fixed_gap_ablation.sh --dry-run

# 后续同一协议评测三个 150k checkpoint，须等共享目录内均已保存
bash script/1108_hot3d_fixed_gap_ablation.sh --step 150000

# 单独评测某一组；其余组完成后可汇总
bash script/1108_hot3d_fixed_gap_ablation.sh --arms C
bash script/1108_hot3d_fixed_gap_ablation.sh --summarize-only
```

默认输出：`/inspire/hdd/global_user/ky26130/outputs/hot3d_fixed_gap_ablation_20261108/`。

- `manifest.json`：固定缺失位置、观察支持、数据来源、筛选排除原因和 SHA256。
- `step00050000/preflight.json`：checkpoint 实际步数和配置身份。
- `step00050000/{A,B,C}/per_seq/seq_*.json`：逐片段/手/缺失长度的 clean 与 masked 评分。
- `step00050000/{A,B,C}/predictions/seq_*.pt`：clean 与 masked 相机坐标关节点，便于检查和重新评分。
- `step00050000/{A,B,C}/metrics.json`：各组结果。
- `step00050000/comparison.json` 和 `comparison.md`：三组完整后生成；JSON 同时记录 B−A、C−B，负值表示误差下降。

允许按序列续跑，仅复用数据、checkpoint、代码身份均一致的结果。数据、协议或推理代码改变时拒绝复用旧结果，应另选 `--output-root`。同一节点同时运行相同 arm 不受支持。

## 固定协议

候选是与现有重建评测一致的 common70、每段 150 帧。逐个手要求有连续 **60 帧** 同时具备 shared-YOLO 检测、HaMeR 特征、official-v7 GT 有效标记，且前后各有 5 帧相同支持。确定性的 seed=20261108 从可用位置中选择一个；不读取任何模型预测来选择位置。

当前预检得到 **63 个 clip、105 个 clip-hand**；原 140 个 clip-hand 中 35 个不满足这一严格支持要求，逐项记录于 manifest。每个长度使用完全相同的 105 个 clip-hand，不能把结果称为所有 common70 缺失场景的无条件平均。

在同一中心分别遮掉 15、30、60 帧；每次仅遮一只手，另一只手的条件保留。三个长度分别有 1,575 / 3,150 / 6,300 个缺失 hand-frames。长缺失的可见帧更少，跨长度的可见段均值不属于完全相同的帧集合。

模型输入遮掉目标手相应时段的 HaMeR 特征、检测框及其 CLIFF 条件，数值和 mask 同时清空。GT kp2d、GT wrist、初始 MANO、GT 动作和文本不提供给任何组；共享相机轨迹、另一只手以及源第 0 帧场景条件保留。缺失段不覆盖第 0 帧。故这是**单手局部观测缺失**评测，不是完整视频帧消失或完全无场景的生成任务。

三组都使用同一个 deterministic regression 推理入口，没有给 C 单独增加 DDIM 采样或迭代次数。这样比较训练目标变化，不混入推理预算变化。

## 解码和评分

主表 crop-camera 平移依赖该帧检测框。隐藏框以后，继续用它解码会泄露观测，而用全零框解码会产生无效平移。因此三组和 clean 对照统一采用：**预测 camera global orientation、局部手姿和 shape，配合预测 C0 平移，通过已知相机外参转换成 camera 平移**。不做 GT 姿态初始化、预测插值、缺失区间的旋转后处理，也不从隐藏检测框解码。

这是一项单独标注的 geometry readout，**绝对 MPJPE 不能与主表 crop-camera MPJPE 直接混用**。每个 checkpoint 在同一 clip 上另跑一次 clean 控制，再在相同目标帧上计算 clean 误差和 masked−clean 增量，区分基础重建能力与缺失输入的影响。

GT 使用与主表相同的 official-v7 MANO 参数和 corrected-left shapedirs，tip joint 定义也保持一致。主指标包括 MPJPE、PA-MPJPE、root-relative MPJPE、wrist L2，单位 mm；分别汇报：

- `missing`：人为隐藏的目标手帧。
- `visible`：同一只手的其余、原本有有效观测和 GT 的帧。
- `all`：以上两者的并集。

评分 mask 在推理之前固定，绝不再次与隐藏后的检测 mask 相交，否则会把需要测的缺失帧删掉。预测非有限值会使该序列失败，不通过删帧改善成绩。聚合按 hand-frame 数量加权；所有缺失长度内每个 clip-hand 的 missing 长度相同。

## 验收边界

已完成真实 common70 输入扫描、三个 50k checkpoint header/配置检查、固定缺失段清理和 batch 形状检查，9 项 CPU 测试全部通过。测试覆盖可重复选择、相同长度集合、GT/输入泄漏、坐标转换、评分不删困难帧及真实 condition builder 的遮挡行为。

初次准备阶段仅执行 CPU 检查。2026-11-08 用户随后明确要求“缺失段评测可以做一下了”，因此已提交上述 GPU 评测任务；是否开始或完成以平台状态和输出文件为准，提交本身不代表已有评测结果。
