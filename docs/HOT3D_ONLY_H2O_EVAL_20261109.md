# HOT3D-only checkpoint 的 H2O 重建评测

用户要求评估 HOT3D-only 训练模型在 H2O 上的 reconstruction metrics。沿用论文 H2O 的冻结 detector 输入：122 段序列、23,179 个有效手帧、相同 GT 和 detected-hand mask；不重新运行检测器或在 H2O 上训练。

## 固定比较点

| 模型 | Step | 训练 seed | 用途 |
| --- | ---: | ---: | --- |
| A：HOT3D regression，无 span | 140k | 42 | 三种 HOT3D 配方同预算比较 |
| B：HOT3D regression，有 span | 140k | 42 | 三种 HOT3D 配方同预算比较 |
| C：HOT3D dual，有 span | 140k | 42 | 三种 HOT3D 配方同预算比较 |
| A：HOT3D regression，无 span | 150k | 42 | 已保存的训练终点 |
| C：HOT3D dual，有 span | 150k | 42 | 与 Full 相同更新数 |
| Full：原多来源 dual | 150k | 43 | 数据对照；训练 seed 与 C 不同 |

B 的 150k HOT3D 指标报告已经生成，但对应权重没有完整同步到持久目录；其容器任务已结束。目前可读的最新 B 权重为 140k。因此三组共同比较统一 140k，不能把 B140k 标成 B150k。Full 与 C150k 都是 4×32，仍存在 seed 差异；不把差异完全归因于数据量。

## 口径与审计

- 所有模型均使用 regression reconstruction 推理，camera-space crop-camera translation 读出，与原 H2O 报告一致。
- 直接复用 `sweep_h2o_checkpoints.worker` 的模型推理和评分；逐序列核对左右手有效帧数、GT schema 和 protocol counts。
- 原 122 个 `sample.pt` 已逐字节 SHA256 核对并复制到 global_user；包含冻结 HaMeR、场景和 GT 张量，不依赖读取原 robot-dna H5 包。报告中的 `gt_reference_root` 仅保留历史来源标识。
- 六个 checkpoint 通过 hard link 固定保留，旁边保存对应 resolved config；校验 checkpoint header 的真实 global_step、文件大小、mtime 和配置 SHA256。
- 明确检查 full-image 条件未启用、重建 kp2d 禁用、motion-camera ProPE 未启用。训练配置和权重没有为 H2O 修改。
- 输出 MPJPE、root-relative MPJPE、PA-MPJPE（mm）、RTE（%）、acceleration error（m/s²）。只有全部 122 段完成后才汇总该模型。

入口：`script/1109_hot3d_only_h2o.sh`。准备检查：`--prepare-only`；只汇总已完成报告：`--summarize-only`。

输出目录：`/inspire/hdd/global_user/ky26130/outputs/hot3d_only_h2o_reconstruction_20261109`，包含 `manifest.json`、各模型日志、`evaluation/<model>/report.json` 和 `comparison.md`。

用户纠正后，误提交的 GPU 评测任务 `job-6963446c-4241-4e3b-8cdc-fd0f2de3c218` 已请求停止，不再使用 GPU 队列评测。

2026-11-09 16:25 UTC 已在当前 CPU 容器 `cpu-body--341acc6ef860-zmaeic7vsk` 启动：六个 checkpoint 并行，每个 worker 8 个 CPU 线程。当前容器配额为 55 核、500 GiB；模型推理与 MANO 评分均使用 CPU，`CUDA_VISIBLE_DEVICES` 清空。CPU/GPU 数值存在微小浮点差异，但六个本次比较点均统一 CPU。

实际启动记录为 `cpu_launch.json`，总日志为 `cpu_launcher.log`，每组还有独立日志；以 `status.json` 和完整 `evaluation/<model>/report.json` 判断完成。入口默认 `--device cpu --cpu-threads 8`。

## 完成结果

六组已全部在当前 CPU 完成，退出码均为 0。`completion_audit.json` 核对了相同的 122 段、逐序列左右手有效帧数、加速度 triplet 数、GT schema 和 23,179 个有效手帧；所有预测覆盖率为 1。误提交的 GPU 评测任务已确认 `job_stopped`，没有用于产生本次结果。

[完整指标表](../../outputs/hot3d_only_h2o_reconstruction_20261109/comparison.md)。150k 的 HOT3D-only C 与 Full 的 MPJPE 分别为 42.4275 / 31.9378 mm，PA-MPJPE 为 9.9271 / 6.8813 mm。Full 的位置和姿态误差更低，但 acceleration error 为 4.8117 versus 4.0316 m/s²，没有改善。

140k 下 A / B / C 的 MPJPE 为 39.7254 / 44.0783 / 42.5160 mm。因此这批 H2O 普通重建结果没有显示 span-mask 或 dual 一定优于无 span 的 regression；它们的补全收益应使用独立缺失段评测说明。

各配置的 train_sources 都没有 H2O 数据来源。结果支持多来源训练在 H2O 上有更好的位置和姿态泛化，但 Full seed43 与 HOT3D seed42 不同，不能把全部差距精确归因于数据规模。
