# HOT3D test 右手 fair-v3 画外补全评测

入口：`bash script/run_hot3d_fair_infill.sh`。默认评测完整 HOT3D test 的右手画外帧；common70
作为与 HandFlow 对齐的固定子集同时汇报，也可用 `--split common70` 单独运行。
这套协议独立于旧的 79-clip Ours/HaWoR 共同成功子集，旧脚本和旧结果不受影响。

主结果固定使用 `shared_yolo`。另提供 `gt_bbox` detector-oracle 对照：它使用完全相同
的完整 test、右手目标、116 个 gap 和 2208 个目标帧，不限制 gap 长度，也不按预测
成功筛选。GT bbox 只用于 GT-frustum 可见的 gap 外条件帧；左右手所有画外 slot 都清除。

## 固定协议

- 主 split：完整 HOT3D test 333 clips；不按任何 checkpoint 的预测成功与否筛选。
- 对齐 split：其中冻结的 common70 子集，只用于与 HandFlow 做同集合比较。
- 只评右手。评分目标：右手 raw MANO GT 存在且 21 个关节中少于 2 个投影在图像内，
  并且独立的 invisible-filled GT 有有限目标。左手只作为联合建模上下文，不计分。
  GT 只由 scorer 读取。
- 已知观测：共享 YOLO `has_bbx_mask` 与对应共享 HaMeR crop feature mask 同时有效。
  不使用 GT `hand_valid_mask` 决定观测。
- 所有目标 slot 即使 YOLO 有检测也清除 bbox 和 crop token；GT kp2d/wrist 在整个
  输入中禁用；GT MANO、frame-0 MANO token 和 GT bbox 不进入模型。
- 相机轨迹和 checkpoint 原生 scene/full-frame sensor context 保留。因而协议名称是
  “no target local-hand visual”，不是“没有任何视觉信息”。
- known regression x0 在每个 DDIM step 固定。绝对字段按观测帧固定；previous-delta
  GO 只有相邻两帧都观测到时才固定。
- delta-GO 用最近的真实观测 regression GO 作锚点；两侧都有时固定优先左侧。完全
  无观测的 gap 仍保留并显示 coverage，主表不把它与可锚定 gap 混在一起。
- 默认 DDIM-2、eta=0，固定 3 个 seed。Regression、几何旋转插值/单侧保持和 DDIM
  在完全相同的输入与目标上比较。

当前冻结 right-only all-test 统计应为：333 clips，其中 85 个含评分目标；116 个 gap、
2208 个右手 hand-frame。上下文为 63 个 two-sided、24 个 left-only、29 个
right-only，没有 no-anchor。common70 子集为 70 clips、19 个目标 clips、23 个 gap、
333 个右手 hand-frame。脚本每次都会对冻结 manifest 与当前 source identity 做一致性检查。

## 使用

先做只读预检：

```bash
bash script/run_hot3d_fair_infill.sh \
  --run-dir /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547 \
  --check-only
```

单 clip 端到端 smoke：

```bash
bash script/run_hot3d_fair_infill.sh \
  --run-dir /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547 \
  --device cuda:0 --limit 1 --seeds 1234
```

正式 all-test 评测使用默认 3 seeds，去掉 `--limit`：

```bash
bash script/run_hot3d_fair_infill.sh \
  --run-dir /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547 \
  --device cuda:0
```

Regression-initialized low-noise DDIM 使用 regression 预测作为全序列初值，先在指定
原始训练 timestep 加噪，再仅运行该点到 0 的 DDIM suffix。例如：

```bash
bash script/run_hot3d_fair_infill.sh \
  --ckpt /path/to/checkpoint.ckpt \
  --steps 20 \
  --ddim-init regression \
  --warm-start-timestep 50 \
  --seeds 1234 \
  --device cuda:0
```

`--steps` 定义覆盖 0..999 的 DDIM 网格，`--warm-start-timestep` 会映射到该网格中
最近的原始 timestep。请求值、实际值、跳过步数和真正执行的 denoise 步数均写入
`metrics.json/ddim_sampling` 以及每个预测的 `audit`。例如 20-step 网格请求 t=50
时实际为 t=53，只执行 2 步。

支持多个 `--ckpt` / `--run-dir`、`--seq`、`--steps`、`--seeds`、
`--ddim-init noise|regression`、`--warm-start-timestep`、
`--split all_test|common70`、`--phase prepare|infer|score|all` 和 `--force`。
`all_test` 是默认值。若只需与 HandFlow 对齐，可增加 `--split common70`。完整推理
属于 GPU 重任务，代码交付时只运行预检和单元测试。

GT-bbox all-gap 对照使用同一入口：

```bash
bash script/run_hot3d_fair_infill.sh \
  --observation-source gt_bbox \
  --ckpt /path/to/checkpoint.ckpt \
  --device cuda:0
```

其默认 manifest 是
`outputs/hot3d_fair_infill/protocols/hot3d_test_right_gt_bbox_offimage_v1.json`；
GT-bbox HaMeR feature 来自与 canonical GT bbox 匹配的
`hamer_gt_rescale_1p3333333.pt`。该结果必须标为 detector-oracle/controlled ablation，
不能替代 shared-detector 主结果。

## 一键生成 Ours/HaWoR 双协议结果

下面的入口会生成 Ours shared-YOLO all-gap、Ours GT-bbox all-gap，并和冻结的
HaWoR shared/GT-bbox baseline 合并为 `comparison.json` 与 `comparison.md`。默认自动检查
当前 `CUDA_VISIBLE_DEVICES` 暴露的 GPU，选择空闲显存至少 12 GiB 的所有卡；两套协议
各占一组卡并行，每组再按 sequence 分片。所有 shard 完成后统一在 CPU 上做一次全量
score，不会平均各 shard 的指标：

```bash
bash script/run_hot3d_allgap_infill_comparison.sh \
  --ckpt /path/to/checkpoint.ckpt
```

也可以传 run 目录，脚本会选择当前最新 checkpoint：

```bash
bash script/run_hot3d_allgap_infill_comparison.sh \
  --run-dir /path/to/run
```

例如只允许使用物理 0、2、5、7 卡：

```bash
CUDA_VISIBLE_DEVICES=0,2,5,7 \
bash script/run_hot3d_allgap_infill_comparison.sh --ckpt /path/to/checkpoint.ckpt
```

也可用 `--gpus 0,2,5,7` 显式选择当前可见集合中的物理卡，`--max-gpus 4` 限制卡数，
或用 `--min-free-gpu-gib 20` 提高自动选择的空闲显存门槛。`--dry-run` 只显示分配和
命令，不启动推理。需要旧式单卡串行时使用 `--device cuda:0`；此参数会关闭自动多卡。
各 shard 的完整 stdout/stderr 写在：

```text
outputs/hot3d_fair_infill/logs/<run__checkpoint>/
```

已有两份 Ours metrics 时，只重新汇总、不运行 GPU：

```bash
bash script/run_hot3d_allgap_infill_comparison.sh \
  --ours-shared-metrics /path/to/shared/metrics.json \
  --ours-gt-bbox-metrics /path/to/gt_bbox/metrics.json \
  --report-name my_checkpoint_allgap
```

默认报告写到 `outputs/hot3d_fair_infill/comparisons/<checkpoint>/`。可用
`--report-dir` 指定目录；`--refresh-hawor-scores` 会从已有固定 prediction cache
重新进行两套 HaWoR CPU scoring，不会重新运行其 RGB frontend。组合报告除全量主表外，
还会分别为 shared-detector 和 GT-bbox 写出 `1–15`、`16–30`、`31–60`、`61+`
四个互斥 gap 长度区间；JSON 对应字段为 `gap_length_population` 和每套协议下的
`by_gap_length`。

## 指标

all-test 主表使用可锚定目标上的固定 C0、无对齐 MPJPE 和 wrist L2，并报告覆盖率；
同一 JSON 另有 `common70_primary_anchored` 与 `common70_all_targets` scope。
root-relative、PA-MPJPE、逐 gap W/WA 是诊断指标；W/WA 使用目标 GT 拟合，不能作为
主结论。`boundary_velocity_error_mm` 只统计目标与紧邻真实观测之间的边界速度误差。
JSON 还分别保存 all-target、anchor 类型、gap 长度、左右手以及每个 DDIM seed 的结果。
