# HOT3D-only：数据来源、连续缺口与双模式训练消融

**用户 2026-11-07 已明确：停用 T2/data25，使用本页 HOT3D-only 结果与全量结果做数据消融。** 后续询问训练或实验结果，默认检查 A/B/C 的状态、步数、loss、最新已完成 official-v7 eval 和相同步数 Full；排队/未产出结果时明确标注。跟踪清单：[experiment_tracking_20261107.json](../conf/experiment_tracking_20261107.json)。

默认先统一跑 **150,000 optimizer steps**，从头初始化，seed 42，global batch 128。
使用原始 Full-big MLP8 配方的冻结副本；150k 是本轮准备脚本采用的起始预算，可在启动时用 `MAX_STEPS=380000` 或 `580000` 调整。

| 组别 | 训练数据 | 模式 | 人工连续缺口 | GPU | 每卡 batch | 梯度累积 | 主要比较 |
|---|---|---|---|---|---|---|---|
| A | HOT3D | regression | 关闭 | 0,1 | 32 | 2 | A/B：连续缺口训练对重建的影响 |
| B | HOT3D | regression | 原配方 | 2,3 | 32 | 2 | B/C：加入 diffusion 分支的影响 |
| C | HOT3D | regression + diffusion | 原配方 | 4,5,6,7 | 32 | 1 | C/D：增加其他训练数据来源的影响 |
| D | 全量 | regression + diffusion | 原配方 | 复用现有 Full | — | — | 使用同一步数、同评测协议的结果 |

正在运行的全量 regression-only 还能与 B/C/D 构成“HOT3D/全量 × regression/dual”的 2×2 对照。
这比只比较 A 与 D 更能拆开数据和训练方式的作用。HOT3D/全量同时改变数据量与来源多样性，因此论文表述为额外多源训练数据的贡献。原 T2 分层 25% 设计已停用，不再列为待补实验。
同 optimizer steps/global batch 不等于同 FLOPs，dual 每步多一次分支前向/反向。

## 数据与 mask 的准确含义

三组均保留 Full 中以下三个 HOT3D 入口，逐项复用原路径、视觉条件和采样设置：

- `text120_ego_hot3d_hamer_v4`
- `recon120_ego_hot3d_hamer_v4`
- `recon120_ego_hot3d_aria_v3_raw_train`

前两个是同一批片段的不同条件视图，不是两套独立数据集；原采样器仍避免同一原始片段出现在同一个 micro-batch。
训练数据不含 Xperience、HoloAssist 等其他来源。公共的预训练特征编码器、MANO 归一化统计和模型初始化规则仍与 Full 相同，不能声称所有组件都只用 HOT3D 预训练。

这里 **A 的“无 mask”明确指无人工连续 span/gap**：两种模式配置中的 `f_imgseq_span_mask.drop_prob=0`。
B/C 保持原值 0.75、最长 60 帧、最多 3 段，并保留原 `sample_scope=no_text`；不是每个样本都挖洞。
自然不可见帧、有效监督 mask、文本/相机等其他条件规则，以及原来关闭的 kp2d 输入均保持一致。
三组依旧通过条件 mask 形成观测分布，未引入 reconstruction/generation/infilling 三个独立任务开关。

## 启动与输出

八卡同时运行三组：

```bash
bash /inspire/hdd/global_user/ky26130/gen_hand/train_sh/1107_hot3d_ablation_8gpu.sh
```

启动时选择 380k：

```bash
MAX_STEPS=380000 bash /inspire/hdd/global_user/ky26130/gen_hand/train_sh/1107_hot3d_ablation_8gpu.sh
```

默认输出：
`/inspire/qb-ilm2/project/robot-body/public/qiuyang/genhand_hot3d_ablation_20261107/`

每组有独立的 run、端口、日志、watcher 和 keeper，watcher 只使用本组 GPU；默认保留 best5，额外固定保留 50k/100k/150k 以及预算内的 380k/580k 和最终终点。
运行目录包括 `train.log`、`watcher.log`、`keeper.log`、`baseline_config_audit.json`、`launch_commands.json`。
控制台自动转发训练进度与错误。一个组退出时，并行入口继续等待其他组。

数据目录在 global_user；若训练节点没有 robot-body 挂载，可用 `HOT3D_ABLATION_OUTPUT_ROOT=/inspire/hdd/global_user/ky26130/outputs/genhand_hot3d_ablation_20261107` 指定真实共享输出目录。
`CUDA_VISIBLE_DEVICES` 可指定分配的八张物理卡；默认按其顺序拆分 2/2/4。`GPU_GROUP_1/2/3` 和 `MASTER_PORT_1/2/3` 可覆盖，启动器拒绝卡号重叠或重复端口。

单独启动某组时，最后加 `regression_no_span`、`regression_span` 或 `dual_span`，并设置该组自己的 `CUDA_VISIBLE_DEVICES`。
也支持单组独占 8 卡：`NUM_GPUS=8 BATCH_SIZE=16 ACCUMULATE_GRAD_BATCHES=1`，仍保持 global batch 128。
默认拒绝 `CKPT_PATH`/`WEIGHTS_ONLY_CKPT_PATH`，避免误用全量预训练权重而破坏从头训练的对照。

## 训练管理和比较基线

2026-11-08 新增 [A/B/C 固定 15/30/60 帧缺失段评测](HOT3D_FIXED_GAP_EVAL_20261108.md)，使用同一步数的三组 checkpoint，分别报告缺失段、可见段以及不遮挡控制。默认入口为 `bash script/1108_hot3d_fixed_gap_ablation.sh`，已完成 CPU 预检，GPU 推理尚未启动。

HOT3D 的每个 epoch 远短于全量数据，因此新配置使用 `max_epochs=-1`，由 max_steps 停止。
关闭 epoch 内置验证，压低 epoch checkpoint 的触发频率；保留每 10k optimizer steps 的恢复 checkpoint、HOT3D common70 regression / official-v7 评估和 keeper。
两卡组只在完整的两个 micro-batches 后更新；epoch 末尾不足一次累积的 micro-batch 丢弃，防止末步变成 global batch 64。
这一行为通过 opt-in 开关启用，原训练配方保持默认采样行为。

全量 Full 150k 的已有 official-v7 common70 结果：MPJPE **21.3411 mm**、PA-MPJPE **6.0688 mm**，70/70 序列。
来源：[Full 150k 报告](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/auto_eval/official_v7/step_150000/ours_common70.json)。
论文主表 Full 580k 的 18.19 mm 属于不同预算，应单独报告，不能直接拿它计算本轮 150k 的提升。
现有训练代码与历史版本不承诺逐位一致；各次训练仍保存 provenance。

## 已完成的轻量验收

- 三组实际训练配置、watcher/keeper CLI 的 dry-run 通过；不读取当前 mutable defaults 或 local overrides。
- 三组 HOT3D 与 sidecar 目录 preflight 通过。
- 14 项 CPU 测试通过：新配置隔离、GPU/监控组隔离、预算与错误 checkpoint 防护、2 卡累积与 4 卡单次更新使用相同样本集合，以及旧 launcher 回归检查。
- Bash/Python 语法检查通过。
- 未启动 GPU 训练；三组并行的显存峰值、实际 step 耗时及完整训练仍需在分配的 H100 节点验证。
