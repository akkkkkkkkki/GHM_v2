# 全量数据 Full / T6 固定缺失段评测

2026-11-09 用户要求补全量模型的缺失段评测。150k 和 180k 两组匹配 checkpoint 均已完成；每个 checkpoint 比较 Full seed43（有 span mask）与 T6 seed42（去掉 span mask）。两者均为全量数据、dual-mode、4 卡 × 每卡 batch 32、梯度累积 1，推理均使用 deterministic regression。

## 已完成结果

下表为固定缺失段上的绝对 MPJPE，单位 mm，越低越好。所有结果使用相同的 native C0 translation 解码，不能与主表的 crop-camera MPJPE 混在一起。

| checkpoint | 缺失帧数 | Full，有 span mask | T6，无 span mask | Full 相对误差降低 |
|---:|---:|---:|---:|---:|
| 150k | 15 | 48.806 | 59.662 | 18.2% |
| 150k | 30 | 59.343 | 77.889 | 23.8% |
| 150k | 60 | 70.272 | 103.568 | 32.1% |
| 180k | 15 | 46.319 | 59.343 | 21.9% |
| 180k | 30 | 57.236 | 81.321 | 29.6% |
| 180k | 60 | 68.642 | 107.672 | 36.2% |

无遮挡控制评测使用完全相同的帧和解码。150k、60 帧区域的 clean MPJPE 分别为 Full 40.561、T6 40.583 mm，遮挡导致的增量分别为 29.711、62.985 mm。180k 相应 clean 值为 38.496、39.685 mm，遮挡增量为 30.146、67.987 mm。缺失段优势远大于 clean 的整体误差差异。

180k、60 帧缺失段的 PA-MPJPE 为 Full 7.424、T6 8.070 mm；root-relative MPJPE 为 25.792、29.309 mm；wrist error 为 62.461、100.519 mm。180k、15 帧的 PA-MPJPE 则为 6.578、6.554 mm，没有优势。不能声称所有长度的所有指标均改善。

两个训练 seed 不同，因此这是支持 span-mask 补全收益的实验结果，不是固定 seed、仅改变 mask 的严格因果对照。两个 checkpoint 来自同一对训练，不能作为两次独立 seed 重复。配置审计还记录了训练停止上限、日志设置及后来显式写为 false 的选项差异；数据配比、优化器和学习率配置相同。

## 固定协议与验收

直接复用 [HOT3D 固定缺失段协议](HOT3D_FIXED_GAP_EVAL_20261108.md) 的冻结 manifest，不重新挑选片段或缺失位置：63 个符合条件的 clip、105 个 clip-hand，每个都评测嵌套的 15/30/60 帧缺失。每次只隐藏一只手的视觉特征与 bbox/CLIFF；另一只手、源第 0 帧场景和相机轨迹保留。无文本、GT wrist、GT kp2d、MANO0 输入。

每组均完成 63 个片段、945 条评分、63 个预测文件；三个缺失长度分别评分 1575/3150/6300 个 hand-frames。四组样例、帧集合、manifest hash 和推理代码身份一致，无删帧、非有限值或漏测。输入 dry-run 和既有 9 项 CPU 协议测试通过。

## 执行与产物

入口：`bash script/1109_full_data_fixed_gap_ablation.sh`。默认步数为 150000、180000；支持 `--dry-run`、`--steps 180000 --arms full` 和 `--summarize-only`。已完成结果支持按相同 provenance 复用，无需再次提交 GPU。

输出根目录：`/inspire/hdd/global_user/ky26130/outputs/full_data_fixed_gap_ablation_20261109/`。

- `selection.json`、`frozen_runs/`：原运行路径、训练 seed、固定 checkpoint 与原始配置副本。旧 Full seed42 未保留这两个匹配步数，采用同为 4×32 的 Full seed43。
- `evaluation/manifest.json`：与此前 HOT3D-only 50k 评测完全相同的冻结样例。
- `evaluation/step00150000/`、`evaluation/step00180000/`：每组 provenance、逐片段评分、预测、metrics 和配对比较。
- `comparison.md`：跨两个 checkpoint 的结果表。
- `completion_audit.json`：完整性、样例一致性、帧数和代码身份检查。
- `worker_probe.json`、`worker_post_eval.json`、`launch_status.json`：资源占用、执行和结束状态。

推理使用现有任务 `job-9ab43f84-ac44-4038-8ea8-59f050fd50e8` 中 HOT3D C 完成训练及最终 150k 自动评测后释放的 GPU 4–7。启动前检查 final checkpoint、最终评测状态以及 GPU 无进程且显存空闲；四组各占一张卡。HOT3D A/B 继续使用 GPU 0–3，未停止或更改其训练。没有新建 GPU 资源申请。
