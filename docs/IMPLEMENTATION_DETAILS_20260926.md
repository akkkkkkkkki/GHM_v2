# Implementation Details

整理日期：2026-09-26。本文以最近一周最常被引用的 **Full-big** run 为主，记录实际训练配置，并列出常用对照实验的差异。

## 可用于论文的英文正文

We implement our model in PyTorch and train it with PyTorch Lightning on eight GPUs using bfloat16 mixed precision. The denoising transformer has 12 layers, a hidden dimension of 512, 16 attention heads, an MLP expansion ratio of 8, and a dropout rate of 0.1. Training clips contain at most 120 frames. We use AdamW with a peak learning rate of 1e-4, weight decay of 0.01, and momentum coefficients of (0.9, 0.999). The learning rate increases linearly from 5e-5 to 1e-4 over the first 4,000 optimizer updates, then follows a cosine decay to 5e-5 at update 200,000 and remains constant thereafter. Each GPU processes 16 clips per update without gradient accumulation, giving an effective batch size of 128. We clip gradients separately for the camera prediction head and the remaining trainable parameters, with norm thresholds of 0.5 and 1.0, respectively. The model is trained jointly with regression and diffusion objectives. Diffusion training uses 1,000 noise timesteps, a cosine noise schedule, and uniform timestep sampling. We use a training seed of 42.

以上正文对应 Full-big，不能直接套用到所有消融实验。Weight decay 为优化器配置值；当前优化器实现对 direct camera 输出 bias 单独设置 `weight_decay=0`，因此不应写成所有参数都施加相同衰减。

## 主实验的具体设置

主 run：`0917_xperience_holoassist_full_big_no_latentact_20260917_171017`。

| 项目 | 设置 |
| --- | --- |
| 优化器 | AdamW |
| Adam betas | `(0.9, 0.999)` |
| 配置 weight decay | `0.01` |
| 峰值学习率 | `1e-4` |
| Warmup | 前 4,000 个 optimizer steps，从 `5e-5` 线性升至 `1e-4` |
| Warmup 后的调度 | Cosine decay，在总 step 200,000 达到 `5e-5`，之后保持不变 |
| Scheduler 更新频率 | 每个 optimizer step 更新一次 |
| GPU 数量 | 8 |
| 每卡 batch size | 16 个序列/片段 |
| 梯度累积 | 1，即不累积多个 batch |
| 有效全局 batch size | `8 × 16 × 1 = 128` 个序列/片段 |
| 数值精度 | `bf16-mixed` |
| 分组梯度裁剪 | `pred_cam_head` 阈值 `0.5`；其余可训练参数阈值 `1.0`；每步执行 |
| Batch 构造 | `sequence` 模式 |
| DataLoader workers | 每个训练进程 4 个 |
| 初始化与随机种子 | 训练脚本指定 scratch，seed `42`；输入特征包含预计算的预训练编码器特征 |
| Transformer | 12 层，hidden size 512，16 heads，MLP ratio 8，dropout 0.1 |
| 最大序列长度 | 120 帧 |
| 训练滑窗配置 | window size 120，stride 10，允许短片段，`consistent_text=true` |
| 训练模式 | `regression` 与 `diffusion` 联合训练；`generation_sources_diffusion_only=false` |
| Diffusion 训练 | 1,000 timesteps，cosine noise schedule，uniform timestep sampling |
| 验证 | 每 5 epochs；每卡 validation batch size 4 |
| 日志 | TensorBoard，每 50 steps 记录 |
| 恢复 checkpoint | 每 10,000 optimizer steps 保存 |
| 训练时长上限 | 配置为 500 epochs，`max_steps=-1`；不代表实际完成了 500 epochs |

有效 batch size 按输入片段计算。同一个 batch 上计算 regression 和 diffusion 两种目标，不把全局 batch 再乘 2。学习率调度中的 200k 包含前 4k warmup，不是 warmup 后再训练 200k；200k 也不是训练停止点。

Full-big 使用 16 个训练 source 条目，其中 8 个是文本/生成来源、8 个是无文本重建来源；这不表示两个任务按 1:1 抽样。HoloAssist 来源使用排除了 LatentAct tasks/test 重合动作的训练视图，并使用与窗口起始坐标对齐的坐标文本。训练时不在线运行 T5、HaMeR 或 DA3；配置中 `load_llm=false`、`online_hamer.enabled=false`、`online_da3.enabled=false`。

## 常用 runs 的参数差异

下表均来自对应 run 保存的 `resolved_config.yaml`。五个 run 的 AdamW 配置均为 `lr=1e-4`、`weight_decay=0.01`、`betas=(0.9, 0.999)`，均使用 8 GPUs、BF16 mixed precision、12 层/512 维/16 heads，以及上述分组梯度裁剪设置。

| Run 简称 | 每卡 batch | 梯度累积 | 全局 batch | MLP ratio | Warmup | LR floor | 到达 floor 的总 step |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Full-big | 16 | 1 | 128 | 8 | 4k，`5e-5 → 1e-4` | `5e-5` | 200k |
| Base HoloAssist | 16 | 1 | 128 | 4 | 无 | `1e-6` | 200k |
| MLP8 | 8 | 2 | 128 | 8 | 无 | `1e-6` | 200k |
| LR warmup | 16 | 1 | 128 | 4 | 4k，`5e-5 → 1e-4` | `5e-5` | 200k |
| No C0–Ci consistency | 16 | 1 | 128 | 4 | 4k，`5e-5 → 1e-4` | `5e-5` | 200k |

无 warmup 的两个 run 从 `1e-4` 直接做 cosine decay；所有上述调度在到达各自 floor 后保持不变。MLP8 的每卡 batch 是 8，不能因为有效 batch 同为 128 就写成所有 runs 都是每卡 16。

## Run 选择依据与来源

“最近一周用得最多”以 **2026-09-19 至整理时，`script/`、`docs/`、`train_sh/` 下最近修改的 `.py/.sh/.md/.tsv` 文件中，对完整 run 名的独立文件引用数**作为可核查的代理指标。同一文件重复提及只计一次，自动生成的评估报告不计入。这个计数不等同于实际启动次数或 GPU 使用时长；本文件不计入统计。

| 简称 | 引用文件数 | Run 的实际配置 |
| --- | ---: | --- |
| Full-big | 23 | [0917 full_big，171017](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/resolved_config.yaml) |
| Base HoloAssist | 9 | [0910 base，221702](../../outputs/runs/0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/resolved_config.yaml) |
| MLP8 | 8 | [0912 mlp8，230302](../../outputs/runs/0912_xperience_holoassist_mlp8_20260912_230302/resolved_config.yaml) |
| LR warmup | 6 | [0912 warmup，105019](../../outputs/runs/0912_xperience_holoassist_lr_warmup4k_min5e5_20260912_105019/resolved_config.yaml) |
| No C0–Ci consistency | 5 | [0917 no consistency，134206](../../outputs/runs/0917_xperience_holoassist_lr_warmup_no_c0ci_consistency_20260917_134206/resolved_config.yaml) |

参数核对优先使用 run 保存的配置和实验备注，而非目前可能已修改的通用默认配置。Warmup 的 4,000 steps 和起始学习率由 scheduler 的构造默认值补充，并与启动脚本的说明相互核对。

- [Full-big 实验备注：seed、batching mode、实际来源](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/experiment_note.txt)
- [Full-big 启动脚本](../train_sh/0917_xperience_holoassist_full_big_no_latentact.sh)
- [学习率调度实现](../model/utils/lr_scheduler.py)
- [优化器与联合训练实现](../model/gen_hand.py)
- [梯度裁剪与 Trainer 设置](../script/train_minimal.py)
- [350k checkpoint 的 generation 评估协议](0917_step350k_generation_evaluation_protocol.md)
- [450k checkpoint 的 reconstruction 评估协议](FULLBIG450K_ALL333_WORLD.md)

350k 和 450k 是上述具体评估协议选用的 checkpoint step，不是统一训练预算。GPU 型号、训练耗时和最终采用的 checkpoint 应按最终论文实验记录另行填写；现有配置只确认使用 8 GPUs。Diffusion 训练 timesteps 与推理 DDIM steps 也应分别报告，后者依具体评估协议而定。
