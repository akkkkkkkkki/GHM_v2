# T4 / T6 / T2 训练入口

**2026-11-07 更新：T2/data25 已由用户停止并停用。** 原 T2 启动入口和直接训练入口均拦截该实验，不自动恢复；下文 T2 说明仅作历史记录。数据消融改用 [HOT3D-only 三组](HOT3D_ONLY_ABLATION_20261107.md)。后续默认监控清单及 eval 路径见 [experiment_tracking_20261107.json](../conf/experiment_tracking_20261107.json)。

## Full-big MANO0 dropout：四卡、从头训练到 580K

新增独立入口 [1106_full_big_mano0_dropout_p50_4gpu_580k.sh](../train_sh/1106_full_big_mano0_dropout_p50_4gpu_580k.sh)，使用原 0917 Full-big MLP8 的完整冻结配置；默认 seed42，4 卡 × 每卡 batch32 × accumulation1 = global128。唯一研究变量是 `model.model_cfg.mano0_dropout_prob: 0.5`：仅在训练时，对原本有效且允许输入的 MANO0 按样本抽一次随机数，双手同时替换为已有 learned empty tokens。两种训练模式都应用；数据、loss、wrist/text/scene/图像条件采样保持原配方，推理不随机丢弃。未配置此项的旧实验默认概率为 0，保留原行为和随机数流。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_sh/1106_full_big_mano0_dropout_p50_4gpu_580k.sh
# 同一配方独立 seed43：在上一条命令末尾加 --seed 43
# 检查而不启动：加 --dry-run 或 --preflight-only
```

默认输出 `/inspire/hdd/global_user/ky26130/outputs/genhand_mano0_dropout580_20261106/seed42/`，seed43 使用同根下的 `seed43/`。可用 `MANO0_DROPOUT580_OUTPUT_ROOT` 改到其他 global_user 子目录。自动启动 watcher/keeper，每 10K 尝试 official-v7 回归评测，keeper 保存 best5，并单独固定保留 150K/380K/580K 和最终 checkpoint。watcher 限制在对应四卡内，有足够显存才运行。此项是新的条件采样实验，尚无训练结果，不能预先声称改善文本遵循。

## 原有 T4 / T6 / T2

三套脚本均从头训练，使用 Full-big 当时保存的配置快照；默认 8 卡 × 每卡 batch 16 × accumulation 1，global batch 128，seed 42，380,000 optimizer steps。共同保留 regression + diffusion。380K 用于与现存 Full-big 380K checkpoint 配对，不能混用论文里的 580K 重建数字。

| 实验 | 入口 | 唯一研究变量 | 回答的审稿问题 |
|---|---|---|---|
| T4 | [1106_rebuttal_t4_no_semantic_text.sh](../train_sh/1106_rebuttal_t4_no_semantic_text.sh) | 移除动作、对象、手别等语言语义；保留坐标数值、原 mask 采样与 dual-mode | semantic text 是否改善 motion modeling |
| T6 | [1106_rebuttal_t6_no_span_mask.sh](../train_sh/1106_rebuttal_t6_no_span_mask.sh) | 两种模式的人工连续 gap `drop_prob` 从 0.75 改为 0 | 连续缺口训练对补全及其他能力的贡献 |
| T2（已停用） | 原 [1106_rebuttal_t2_data25.sh](../train_sh/1106_rebuttal_t2_data25.sh)，现拒绝启动 | 旧 25% 多源数据设计；结果保留为历史记录 | 当前由 HOT3D-only 对照替代 |

配置核对时修正了两个实际混杂：三套显式设置 `motion_camera_prope=false`，并用 `camera_condition_fp32=false` / `geometry_loss_fp32=false` 恢复原 Full-big 的 AMP 计算路径，避免带入后来强制 FP32 的相机条件和几何 loss 修改；T2 中原本共用目录的 HOT3D text/recon 来源继续共用同一个子集目录，保留 sampler 按包路径判断序列重复的规则。其他实验的精度默认行为保持不变。

论文主消融统一取 **380K 固定 step**，配对使用相同测试片段、有效帧、相机输入、推理模式和数值精度。`best5` 用于保存候选，不将基于 HOT3D test/common70 分数选出的各自最佳 checkpoint 代替这一主比较。T6 的结论限于人工连续缺口训练的贡献；T2 的结论是固定优化步数下数据量的影响；二者不能直接量化所有 R/G/I 联合训练的净收益。

在仓库根目录执行需要的那条命令即可，每条都会自动管理自己的 watcher 和 keeper。以下是三个独立入口；一台 8 卡机器上按顺序运行，不要同时占用同一组训练卡。

```bash
bash train_sh/1106_rebuttal_t4_no_semantic_text.sh
bash train_sh/1106_rebuttal_t6_no_span_mask.sh
# T2 已停用：不执行 1106_rebuttal_t2_data25.sh
```

8 张 H100 上可用 [4+4 并行入口](../train_sh/1106_rebuttal_parallel_4gpu.sh)：

```bash
bash train_sh/1106_rebuttal_parallel_4gpu.sh
```

默认 T4 使用物理 GPU 0–3，T6 使用 4–7；每卡 batch 32、accumulation 1，每个实验的 global batch 仍是 128，学习率和步数保持原配置。两组使用独立端口、run 目录和监控进程，watcher 也限制在本组 GPU。入口会先对两个实际配置做 dry-run，再启动任务；不会停止已有训练，须在这 8 张卡可用于这两个实验时运行。历史入口支持过 `t4 t2` / `t6 t2`；T2 停用后这两种组合会在预检查时拒绝启动。`DRY_RUN=1` 只验证配置。若 batch 32 的峰值显存不够，可设 `PARALLEL_BATCH_SIZE=16`，入口自动改为 accumulation 2，仍保持 global batch 128。

并行只提高资源利用率，不保证总工期减半。若单模型 8 卡的 step 时间为 t，4 卡 batch 32 的两个模型 step 时间分别为 t₁/t₂，则相同步数的并行工期近似取两者最大值，依次训练近似为 2t；需用稳定训练日志确认并行是否更快。T4 首次 T5 缓存准备时间另计。

T2 也有[独立四卡入口](../train_sh/1106_rebuttal_t2_data25_4gpu.sh)，可在一组卡空出后运行：

```bash
GPU_IDS=0,1,2,3 bash train_sh/1106_rebuttal_t2_data25_4gpu.sh
# 若使用另一组卡，将 GPU_IDS 改为 4,5,6,7。
```

默认每卡 batch 32、accumulation 1、global batch 128、seed 42、380K；仍使用同一 T2 配置。未指定 `GPU_IDS` 时，选择继承的 `CUDA_VISIBLE_DEVICES` 中前四张卡；没有该变量时使用 0–3。仅接受物理数字 GPU ID，不能超出继承的分配范围；watcher 同步限制在选中的四张卡。T2 端口默认 29612，数据准备、public 输出和 best5 keeper 均自动管理。可加 `DRY_RUN=1` 检查实际配置，不启动训练；若需降低每卡 batch，可同时设 `BATCH_SIZE=16 ACCUMULATE_GRAD_BATCHES=2` 保持 global batch 128。

默认输出根目录：

```text
/inspire/qb-ilm2/project/robot-body/public/qiuyang/genhand_rebuttal_20261106
```

每次启动使用独立时间戳，路径为 `runs/<experiment>_<timestamp>/`。训练 loss/进度在 `train.log`，评估进度在 `watcher.log`，选优记录在 `keeper.log`。TensorBoard、resolved_config、代码指纹和原始启动命令一并保存在 run 目录。

## 自动准备与 checkpoint 管理

- **复用已有特征索引**：各入口在启动 DDP 前，从旧 Full-big 的 `gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices` 复制可验证的视觉/scene 索引到自己的输出缓存目录。校验 schema、identity 哈希、目录 inode/mtime；训练加载时仍按自己的数据路径再次校验。旧目录只读，不重提特征。已存在或正在构建的索引不覆盖，过期索引跳过；记录保存在 run 下的 `sidecar_index_reuse.json`。此修复也覆盖 Full seed43、regression-only 和 no-consistency 的共用启动器，避免因为新建输出缓存目录而重复扫描已有特征。
- **580K 入口复用长度表**：Full seed43、regression-only、no-consistency 启动前还会检查仓库原 `.cache/sequence_lengths`。仅复用与归档 Full-big 同一数据目录、文件列表/顺序完全匹配且包文件没有在旧表生成后修改的缓存；持有构建锁的表跳过。记录为 `sequence_length_reuse.json`。这是“样本文件→帧数”的表，用于滑窗和 batching，与上面的“样本 ID→特征文件路径”索引不同。T2/T4/T6 默认本来就使用仓库长度缓存。
- **T4 首次启动**：自动读取现有 aligned coordinate text，提取按原顺序排列的 `<x,y>` 数值，用相同本地 T5-3b 编码为 geometry-only 文本缓存。无坐标的文本内容置零。缓存位于 `prepared/t4_geometry_text/`，支持编码中断后继续；下次启动复用。此阶段会用一张 GPU，完成后才启动多卡训练。既有 `has_text`、`has_coord_sample` 及全部非文本 mask 不改。
- **T6**：直接进入训练。只关闭人为连续缺口；自然缺失、普通模态 dropout、loss、数据来源都保持。
- **T2 首次启动**：自动按 metadata 建立原视频索引，生成固定 symlink 子集与 manifest，位于 `prepared/t2_data25_seed42/`。text/recon、HOT3D clip/raw 共享同一个视频选择；OakInk validall 也与对应视图联动。原来共用训练目录的来源还会共用子集路径。样本文件不复制、不修改。每个数据集按视频数取 `ceil(25% × 视频数)`，实际包数/帧数比例会有差异，manifest 记录实际统计。验证集不变，原有各 source 的 `epoch_sample_rate` 不变。读取不到可靠视频 ID 会报错，不会退化成按窗口抽样。
- 每 **10,000 steps** 保存 rolling recovery checkpoint，watcher 自动做原有 **HOT3D common70 regression + official-v7 重评分**。GPU 有足够空闲显存才开始评估；没有空余时自动排队，训练完成后继续处理。
- keeper 按既有 `MPJPE / PA-MPJPE / native W-MPJPE / WA-MPJPE` 组合分数选优，最多保留 **5 个已评估候选**，目录为 `checkpoints/eval_keep/official_v7_best5/`。
- 待评估候选会保留到有有效分数，此外还有 rolling recovery、普通 validation checkpoint 和 `final.ckpt`，因此磁盘上暂时可以超过 5 个 checkpoint。keeper 只清理它自己管理的候选与选优目录。
- 正常结束时等待 watcher 完成，再让 keeper 整理最后一次分数。中断或子进程失败时，启动器会停止本次启动的训练和监控进程；缓存与已有 checkpoint 保留。

## 可调参数

| 环境变量 | 默认值 / 约束 |
|---|---|
| `MAX_STEPS` | `380000`；须为 10000 的正整数倍；对比基线也要用相同预算 |
| `NUM_GPUS`, `BATCH_SIZE`, `ACCUMULATE_GRAD_BATCHES` | `8`, `16`, `1`；三者乘积固定 128 |
| `TRAIN_SEED` | `42`；T2 子集选择 seed 另固定为 42，以便不同训练 seed 使用同一数据 |
| `NUM_WORKERS` | 每卡 `4` |
| `MASTER_PORT` | T4=`29614`，T6=`29616`，T2=`29612` |
| `WATCHER_GPU_IDS` | `auto`；可指定评估 GPU |
| `WATCHER_MIN_FREE_GPU_MIB` | `12000` |
| `T4_PREP_DEVICE`, `T4_PREP_BATCH_SIZE` | `cuda:0`, `16`；仅用于首次 T5 缓存编码 |
| `REBUTTAL_OUTPUT_ROOT` | 上述 public 路径；替换路径也须在 robot-body/public 下 |
| `DRY_RUN=1` | 只检查实际配置及训练/监控 CLI，不生成数据、不启动 GPU 任务或监控 |
| `PREFLIGHT_ONLY=1` | 完成 T4/T2 数据准备和路径检查后退出；不启动训练/监控 |

T2 固定相同 optimizer steps，所以数据减少不代表训练时间降到四分之一；它控制训练预算，测量可见数据量的影响。

## 380K 共同预算与 Table 1 的已有结果

已核对 Full-big 380K / 580K 的 HOT3D common70 official-v7 原始报告：70 个 clip 列表、GT schema、protocol mask、每序列有效手帧与加速度 triplet 数一致；共有 17,569 个有效手帧。380K 权重仍保存在原 run 的 `checkpoints/diversity_pinned/step00380000.ckpt`。

| 数据集 / checkpoint | MPJPE ↓ | RA-MPJPE ↓ | PA-MPJPE ↓ | RTE % ↓ | Accel. m/s² ↓ |
|---|---:|---:|---:|---:|---:|
| HOT3D：主表 Full-big 580K | 18.19 | 12.70 | 5.56 | 1.28 | 4.68 |
| HOT3D：Full-big 380K | 19.25 | 12.85 | 5.70 | 1.30 | 5.23 |
| H2O：当前主表行 | 35.79 | 14.07 | 6.89 | 2.58 | 4.10 |
| H2O：Full-big 380K | 31.08 | 17.92 | 6.88 | 2.90 | 4.15 |

位置误差单位 mm。HOT3D 的 380K 相对 580K，MPJPE 增加 1.064 mm（5.85%）、PA 增加 0.133 mm；仍比 HandFlow 的 24.51 mm 低 21.44%。步数减少 34.48%，不是对实际 wall-clock 提速的承诺。380K 还与论文 generation 使用的 checkpoint 一致。

**H2O 需要另说明来源：**当前主表的 35.79 / 14.07 / 6.89 / 2.58 / 4.10 对应 `0919_xperience_holoassist_full_big_low_noise_warmup` 的 epoch09，实际 step 208,300；不是 Full-big 580K。论文中“H2O 仍用 300K”的注释已经过时。Full-big 380K 的绝对位置误差更好，但 root-relative 姿态误差更差，不能说统一 380K 后整张表各指标都保持不变。

来源：[HOT3D 380K](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/auto_eval/official_v7/step_380000/ours_common70.json)、[HOT3D 580K](../../outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/auto_eval/official_v7/step_580000/ours_common70.json)、[H2O 380K](../../outputs/shared_detector_eval/h2o_ckpt_sweep_20260923/fullbig_380k/report.json)、[H2O 主表来源](../../outputs/shared_detector_eval/h2o_ckpt_sweep_20260923/low_noise_epoch09/report.json)、[当前主表](../../iclr27-GHM/sections/tables/estimation_camera.tex)。

建议新增消融统一 380K，并在 rebuttal 中给出 Full-380K 与主表 HOT3D Full-580K 的预算对照；无须为了让消融表 Full 行也等于 18.19 而把每组都训到 580K。统一的是 optimizer steps，消融模型的误差是待测结果，不以“达到 19.25”为停止条件。

以下英文供补实验完成并按此协议评测后使用；当前尚未得到这些新消融结果：

> For the additional ablations, we use a common budget of 380K optimization steps and report the full model at the same budget. On HOT3D, this full-model checkpoint achieves 19.25 mm MPJPE, compared with 18.19 mm for the 580K checkpoint in Table 1. We report this budget comparison explicitly and assess each ablation relative to the matched 380K reference, using the same evaluation protocol.

## 验收标准与已检查范围

- 三个入口分别解析为自己的实验配置；输出、缓存、评估结果与 checkpoint 写入 public 下。
- T4 在真实 `prepare_batch → create_condition_mask` 路径、两种模式及多个随机种子下，除 encoded text 内容外，输入/监督 mask、融合的非文本条件及随机数状态与 Full 一致。
- T2 的选择固定且与遍历顺序无关；同一视频的关联视图一起入选；重复启动复用 manifest，发现子集被修改则报错。
- 模型、数据、optimizer/scheduler 配方来自 [Full-big 配置快照](../conf/experiment/1106_rebuttal_full_big_frozen.yaml)。当前工作区训练代码的指纹随 run 保存；配置快照本身不能证明后来修改过的代码与历史运行完全等价，复用 T0 时仍需核对。
- 已做脚本语法、配置 dry-run 和 CPU 单元检查；没有执行完整数据准备、T5 GPU 编码或正式多卡训练。

## Full-big regression-only：固定 580K，与主表配方对齐

2026-11-06 平台启动修复：旧 run 目录是指向 `robot-body/public` 归档的软链接，部分 H200 worker 无法读取，导致 Full seed43 在 `audit_config()` 阶段报 `FileNotFoundError`。基线校验现统一读取仓库内 [原始配置副本](../conf/reference/full_big_0917_171017.yaml)，与旧文件逐字节相同，仍校验原 SHA256；不依赖旧 run 挂载，也不放宽配置对比。此修复覆盖 regression-only、Full seed43 和 no-consistency 两个 seed；T2/T4/T6 不使用该校验函数。新增检查模拟归档不可读，并确认篡改副本仍会被拒绝。

平台提交必须使用 `bash train_sh/*.sh`，或用 genmo Python 执行对应模块。`bash script/launch_no_consistency_seeds_8gpu.py` 会把 Python 当作 shell，出现 `from/import: command not found`；对应正确入口是 `bash train_sh/1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh`。

入口：[1106_full_big_regression_only_580k.sh](../train_sh/1106_full_big_regression_only_580k.sh)。
独立配置：[1106_full_big_regression_only_580k.yaml](../conf/experiment/1106_full_big_regression_only_580k.yaml)。
它直接复制主表 `0917_xperience_holoassist_full_big_no_latentact_20260917_171017/resolved_config.yaml`，绕过当前默认配置和 `config.local.yaml`。启动前核对原始文件 SHA256，并逐项比较完整配置：研究变量只允许 `train_modes=[regression]`；运行管理只改变 `max_steps=580000` 和输出目录。原数据路径提前展开，不受后来 ProPE/bundle 环境变量替换。

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
DRY_RUN=1 bash train_sh/1106_full_big_regression_only_580k.sh
PREFLIGHT_ONLY=1 bash train_sh/1106_full_big_regression_only_580k.sh
bash train_sh/1106_full_big_regression_only_580k.sh
```

- 从头训练，默认 seed 42；固定 8 卡 × batch 16 × accumulation 1，BF16，580K；`TRAIN_SEED` 可用于独立重复。拒绝 `CKPT_PATH`、`WEIGHTS_ONLY_CKPT_PATH` 和与固定预算/batch 不符的环境变量。
- 不增加 motion-camera ProPE，不开启原本关闭的 full-image ProPE；训练 `mask_2d_prob` 仍为 1，重建 kp2d 输入仍关闭。保留原有 kp2d 张量、模块和 2D 监督 loss，避免将“关闭输入”变成修改模型结构或监督。
- 保持原始 MLP ratio 8、4K warmup、LR floor 5e-5、数据来源、随机 mask、consistency 和 rollout loss；没有套用后来的 low-noise、kp2d 或语义消融配方。
- 自动启动 watcher 和 keeper：每 10K 做 HOT3D common70 regression / official-v7 评估，keeper 按已有四项位置指标保留 best5。空闲显存不足时等待；训练结束后继续处理评估。
- **150K / 380K / 580K** 单独保存在 `checkpoints/matched_budget/`，优先硬链接，不受 keeper 清理影响；另保存 `checkpoints/final.ckpt`。论文主对照固定使用 580K，best5 用于归档查看。
- 默认输出 `/inspire/hdd/global_user/ky26130/outputs/genhand_regonly580_20261106/runs/<experiment>_<timestamp>/`，checkpoint、日志、评估与缓存均写入 global_user。可用 `REG580_OUTPUT_ROOT` 换到 `/inspire/hdd/global_user/ky26130` 下其他目录；端口默认 29658，可用 `MASTER_PORT` 修改。
- `WATCHER_GPU_IDS` 默认 `auto`，`WATCHER_MIN_FREE_GPU_MIB` 默认 12000。日志分别是 `train.log`、`watcher.log`、`keeper.log`；`baseline_config_audit.json` 保存基线核对，`launch_commands.json` 保存实际命令。
- 新入口已进行配置 dry-run、路径预检查及 CPU 测试；没有启动训练/评测 GPU 作业。配置一致性不等于历史代码逐字一致；正式训练仍记录当前代码指纹。

## Full-big dual-mode：seed 43，4 卡，每卡 batch 32，580K

入口：[1106_full_big_seed43_4gpu_580k.sh](../train_sh/1106_full_big_seed43_4gpu_580k.sh)。
独立配置：[1106_full_big_seed43_4gpu_580k.yaml](../conf/experiment/1106_full_big_seed43_4gpu_580k.yaml)。
从头训练，保留原始 `regression + diffusion`，固定 seed 43。按用户指定使用 **4 GPUs × batch 32 × accumulation 1 = global batch 128**。不缩放学习率，保留原始 4K warmup、200K scheduler horizon 和 5e-5 floor；训练终点固定为 580,000 optimizer steps。

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
DRY_RUN=1 bash train_sh/1106_full_big_seed43_4gpu_580k.sh
PREFLIGHT_ONLY=1 bash train_sh/1106_full_big_seed43_4gpu_580k.sh
bash train_sh/1106_full_big_seed43_4gpu_580k.sh
```

- 直接复制原始 `0917_171017` Full-big 保存配置；模型、数据、loss、condition mask、optimizer/scheduler 与原始快照逐项一致。只调整设备数、每卡 batch、580K 停止步数及输出目录，seed 43 由训练 CLI 传入。绕过当前默认配置和本地覆盖，不引入后加的 ProPE、kp2d 或 low-noise 设置。
- 自动管理 watcher / keeper，每 10K 进行 HOT3D common70 regression + official-v7 评估，保留 best5；额外固定保留 150K / 380K / 580K 和最终 checkpoint。沿用上一节的日志与异常清理方式。
- **全部输出位于 global_user**：`/inspire/hdd/global_user/ky26130/outputs/genhand_full580_seed43_20261106/`，run 在其 `runs/` 下，评估在 `evaluations/` 下。`FULL580_OUTPUT_ROOT` 可改到该用户 global_user 下其他目录，与 regression-only 的输出变量独立。
- 固定 `TRAIN_SEED=43`、`NUM_GPUS=4`、`BATCH_SIZE=32`、`ACCUMULATE_GRAD_BATCHES=1`、`MAX_STEPS=580000`；继承到其他值会明确报错。默认 `MASTER_PORT=29643`；watcher GPU/空闲显存设置同上一节。`CKPT_PATH` 和 `WEIGHTS_ONLY_CKPT_PATH` 均拒绝使用。
- 已核对训练、watcher、keeper 的实际 CLI 和配置；dry-run、路径预检查及 CPU 检查通过，未启动训练或加载大型权重。4 卡 batch 32 的显存需求未进行 GPU 实测；本入口按用户确认的容量配置。

## Full-big MLP8 w/o consistency：seed 42 / 43，八卡内各占四卡

合并入口：[1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh](../train_sh/1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh)。
两个独立的 DDP 训练同时运行，每个实验 **4 卡 × batch 32 × accumulation 1 = global batch 128**，从头训到 580,000 optimizer steps；不是一个 global batch 256 的训练。

| 实验 | 默认训练与 watcher GPU | DDP 端口 | 独立配置 |
|---|---|---|---|
| w/o consistency，seed 42 | 0,1,2,3 | 29742 | [seed42 YAML](../conf/experiment/1106_full_big_no_consistency_seed42_4gpu_580k.yaml) |
| w/o consistency，seed 43 | 4,5,6,7 | 29743 | [seed43 YAML](../conf/experiment/1106_full_big_no_consistency_seed43_4gpu_580k.yaml) |

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
DRY_RUN=1 bash train_sh/1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh
PREFLIGHT_ONLY=1 bash train_sh/1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh
bash train_sh/1106_full_big_no_consistency_seeds42_43_8gpu_580k.sh
```

- 两份完整配置都来自原始 `0917_171017` Full-big 快照。研究变量仅为 `go_c0_to_ci_consistency=0`、`transl_c0_to_ci_consistency=0`；主 denoiser 保持 **MLP ratio 8**。保留 `global_orient_c0_rollout_chordal=0.0083333333`，rollout 仍作用于 regression / diffusion 两种模式。数据、mask、其余 loss、学习率与 scheduler 均保留；不引入后来的 ProPE、kp2d 输入或 low-noise 配方。
- 启动前核对历史配置 SHA256 和完整配置差异，绕过当前默认配置和本地覆盖。合并入口先完成两个实验的配置与数据路径检查，再启动任一训练；拒绝从旧 checkpoint 恢复。
- 每个 seed 都有独立 watcher / keeper：每 10K 做 HOT3D common70 regression + official-v7 评估，best5 归档，额外固定保留 **150K / 380K / 580K** 和 `final.ckpt`。主比较使用同预算的 580K，不能把不同 seed 的 best step 当作固定终点结果。
- Watcher 被限制在对应训练的四张卡，最多一个评估 GPU worker；空闲显存阈值默认 12000 MiB，不满足时排队，训练结束后继续处理评估。没有额外要求第九张 GPU。
- 全部输出在 `/inspire/hdd/global_user/ky26130/outputs/genhand_no_consistency580_20261106/`。两个 seed 分别使用 `seed42/`、`seed43/` 下的 `runs/`、`evaluations/` 和 `cache/`；合并入口日志在 `launchers/seeds42_43_<timestamp>/seed42.log` 与 `seed43.log`，各 run 内另有 `train.log`、`watcher.log`、`keeper.log`。
- `NO_CONSISTENCY580_OUTPUT_ROOT` 可指定该用户 global_user 内另一根目录。默认按继承的 `CUDA_VISIBLE_DEVICES` 顺序取前四张给 seed42、后四张给 seed43；未设置时使用表中的 0–7。可显式设置 `GPU_GROUP_42` / `GPU_GROUP_43`（各四个物理数字 ID，不可重叠或超出分配），端口可分别用 `MASTER_PORT_42` / `MASTER_PORT_43` 设置。
- 一个 seed 失败时记录失败状态，另一独立实验继续；两者结束后合并入口返回非零状态。停止合并入口时，它会通知两个子 supervisor 清理各自的训练、watcher、keeper。

也可以分别运行四卡入口：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_sh/1106_full_big_no_consistency_seed42_4gpu_580k.sh
CUDA_VISIBLE_DEVICES=4,5,6,7 bash train_sh/1106_full_big_no_consistency_seed43_4gpu_580k.sh
```

验收：两份实际配置相对 Full 配方仅减少两项 consistency 权重，两个 seed 的 GPU/端口/输出相互独立；15 项 CPU 检查和合并入口 dry-run、路径预检查通过。当前训练代码与历史代码的差异仍须按 provenance 核对；这些脚本冻结的是实验配置。后续正式运行与恢复情况见下节。

## 2026-11-07：10K 自动评估失败导致停训的修复

这批 Full seed43、w/o consistency seeds42/43、MANO0 dropout seed42、regression-only 的失败发生在首次 10K 自动评估之后。共享 YOLO 检测器被启动在 `hawor` 的 torch 1.13.0+cu117 环境，日志出现 H100/H200 `sm_90` 不兼容提示，随后检测器进程收到 `SIGFPE`。仅凭该警告不能断定 SIGFPE 的底层原因，也不能说明过去成功评测时的环境有问题。已确定的停训原因是：三次评估重试用尽后，580K supervisor 抛出 `Evaluation exhausted retries` 并主动终止训练；训练日志里的 SIGTERM、DataLoader terminated、EOFError 是之后的清理结果。

- 已撤回自动把共享检测器切换到 genmo 的尝试。真实 H100 上 genmo 的小规模 YOLO GPU 检查通过，只能证明能运行，不能证明与历史检测结果数值等价。对比 seq10–14，在权重、输入和显式阈值一致时，新旧框及部分 detection mask 不同，因此停止使用新算的框补评估。
- `shared_detector_frontend.py` 在 2026-09-01 提交 `9fa7c282` 中已调用 `YOLO.track(..., conf=threshold, persist=True)`；本地 HaWoR `lib/pipeline/tools.py::detect_track` 也调用 `track()`。显式 YOLO 阈值之外，还会启用 Ultralytics 的默认 tracker。2026-11-07 训练 worker 实测：hawor 为 ultralytics 8.4.80 / 默认 TrackTrack，genmo 为 8.2.42 / 默认 BoT-SORT。这不是过去环境版本的证明，历史缓存没有完整记录当时的 tracker 配置。
- 补评估优先复用 `outputs/shared_detector_eval/eval_out/shared_detector_frontend/shared_hawor_yolo_v2_direct_rgb/` 的历史检测缓存。只在权重 SHA256、输入 H5 路径、RGB 路径/大小/mtime 签名、阈值、帧数、类别及格式版本均匹配时复用，记录来源与 NPZ SHA256；原缓存保持不变。缓存不匹配时仍保留原 hawor 解释器，不自动换环境。复用的是检测输入，不是旧模型预测或指标。
- 单个 checkpoint 的评估重试耗尽改为明确警告，保留失败记录并继续训练；最终仍要求固定终点的 official-v7 结果才能标记全部完成。watcher/keeper 继续自动运行。
- 新增 `train_sh/1107_resume_580k.sh` 和 `script/resume_580k_training.py`，仅用于恢复被中断的同一实验。它核对当前配置与原 `resolved_config.yaml` 完全一致，读取最新完整 checkpoint，恢复模型、optimizer、scheduler 和 global step，保留原目录、GPU 数、batch、seed、580K 终点及 best5 keeper。原始 scratch 入口仍拒绝意外加载旧权重。
- 续训前在 `resume_history/<时间>/` 备份原 provenance、配置、说明和评估状态；把失败评估重新排队。执行小规模 GPU 检测器检查后才启动训练。普通 Lightning 中途恢复不承诺逐 batch 的随机采样与未中断运行逐位一致。

恢复点：Full seed43 **12,239**；w/o consistency seed42/43 各 **10,000**；MANO0 dropout seed42 **12,069**；regression-only seed42 **10,000**。两份 regression-only 原任务的配置和 seed 相同，本次只恢复其中一份。四个提交 payload、任务 ID、原平台信息在 `/inspire/hdd/global_user/ky26130/outputs/qz_recovery_20261107/`。

续训入口还修复了一次新引入的预检错误：在 supervisor 内直接调用 YOLO `predict(device=0)` 会把父进程 `CUDA_VISIBLE_DEVICES` 改为 `0`，导致 `job-3eb8cff8-3ead-4842-8cc9-db01f7b8ae85` 的 8 卡训练报 `Invalid device id`。预检现放到独立子进程，检查实际可见卡数及每个请求的设备编号，并验证父进程环境不变。真实 8 张 H100 检查确认前后均可见 8 卡。

验收：恢复/故障隔离与控制台测试共 7 项通过，历史检测缓存复用 2 项与原共享检测协议 17 项通过；上述五个 run 的续训 dry-run 均通过。平台排队和实际训练恢复是不同状态，应以新增恢复日志与训练步数为准。

### 正在运行任务的控制台日志与评估恢复

T4/T6 的 10K 评估也发生检测器 SIGFPE，但其启动器原本没有按 `failed_permanent` 停训，因此训练继续。2026-11-07 在原 worker 上尝试单独补跑两份失败的 10K 评估；发现新旧检测框不同后，在检测阶段停止了补跑，待历史缓存核验后再恢复。补跑不修改运行中 watcher 的内存/状态文件；既有 watcher 会发现完整报告，继续 official-v7 rescore 和 keeper 处理。日志为各 run 的 `auto_eval/logs/step00010000_manual_20261107.log`，状态为 `auto_eval/manual_retry_10000.json`。

05:14 UTC 已核对 common70 全部历史缓存，并向 T2/T4/T6 共用的 public 评估目录恢复了精确检测数组；70/70 片段所有 NPZ 字段（包括 boxes、scores、track IDs、mask）与原缓存逐项一致，原文件 SHA256 保持不变。被替换的临时检测结果已备份，核验记录位于 `outputs/qz_recovery_20261107/reference_detector_restore.json`。T4/T6 随后重启补评估，05:16 日志确认均已跳过重新检测并进入 shared-HaMeR 阶段，最终指标尚未完成。

Full seed43 与 MANO0 的续训已实际推进到 12.4k / 12.2k 左右；它们的第一轮恢复评估提前加载了撤回前的代码，05:15 仅终止了各自独立的评估进程组，由原 watcher 按重试间隔加载最新代码、复用历史检测缓存。训练、watcher、keeper 均未终止。停止时仍在检测阶段，临时检测产物另存于 `outputs/qz_recovery_20261107/detector_before_reference_recovery/`，对应事件记录为 run 内的 `auto_eval/reference_input_retry_20261107.json`。

### hawor 调用与跨项目挂载的后续核验

T4/T6 的平台工作空间是“分布式训练空间”，实际项目是 `robot-body`；排队中的 regression 续训是 `robot-dna`，Full/MANO0/no-consistency 续训是 `embodied-model`。不能用工作空间名称推断项目挂载。实测 T4/T6 能读历史检测缓存，但 Full worker 读不到：`outputs/shared_detector_eval` 是指向 `robot-body/public` 的软链接。`/root/miniconda3/envs/hawor` 则是镜像内实际目录，不是跨项目软链接。

已将 common70 的检测 NPZ、bbox overlay、manifest 精确复制到真正的全局目录 `outputs/shared_detector_reference/shared_hawor_yolo_v2_direct_rgb/hot3d/test/`，保留原文件校验值；父评估优先核验并读取这里。official-v7 使用的固定 HandFlow 报告也复制到 `outputs/shared_detector_reference/hot3d333_official_v7/handflow_common70.json`；仅当原默认报告不可读时使用该副本，显式指定的其他报告不会被替换。Full worker 已实测可读取两类副本，HandFlow 的预测和 ViPE 路径也可读。

进一步在真实 H100 worker 使用 faulthandler 复现：hawor 的 torch 1.13.0+cu117 / ultralytics 8.4.80，执行 `predict(device=0)` 与 `track(device=0)` 均在 YOLO GPU warmup 的 DFL `forward` 处触发 SIGFPE，跟踪关联尚未执行；同环境 CPU 的检测和跟踪通过。原始错误栈保存在 `outputs/qz_recovery_20261107/probe_hawor_runtime.log`。

最终调用修正是：继续使用 `--hawor-python` / `--conda-envs-root` 指定的原环境；检测 frontend 的 `device=auto` 遇到 torch 1.x 和计算能力 9.x 及以上 GPU 时，显式执行 `YOLO.track(..., device="cpu")`。训练与 GHM 推理的设备设置不受影响。去掉了临时 `GENHAND_DETECTOR_PYTHON` 环境变量切换，避免已启动 supervisor 的旧变量继续选中 genmo；新增检测结果记录 Python、torch、ultralytics 与实际设备。检测器启用原生错误栈输出并禁止生成大型 core dump。

修改后的实际 frontend 在 H100、H200 各跑三帧，均正常退出并检出 6 个 hand-frame；记录为 `probe_hawor_runtime_h100.log` / `probe_hawor_runtime_h200.log`。CPU 运行通过不等于与历史 GPU 结果逐位一致，因此现有 common70 仍复用核验过的历史检测数组。32 项检测缓存、设备选择、评估/恢复及控制台测试通过。Full/MANO0 和 no-consistency 的旧评估进程已分别在 05:26、05:27 UTC 单独终止，由原 watcher 等待重试并加载新代码；训练保持运行，完整评估尚未完成。

### qzcli 登录持久化

`/root/.qzcli` 已连接到真实全局目录 `/inspire/hdd/global_user/ky26130/.local/state/qzcli`，原状态有备份。新增 `qzcli login --remember`，仅在登录成功后将凭据原子保存到权限 0600 的配置，目录权限 0700；用户已完成初始化，已验证存在凭据且 worker 可连接。worker 的 WebSocket 401 现复用 qzcli 原有的加锁、失败保护与自动重新登录逻辑，最多重连一次，不回显认证响应中的 cookie。40 项登录、worker 与并发重登测试通过。

原平台控制台只显示心跳或子启动器路径，是因为训练、watcher、keeper 输出重定向到文件，四卡并行入口还会把子启动器输出再次重定向。新增 `script/live_training_console.py`，保留完整文件日志，同时向最外层启动进程的控制台管道转发训练进度（约每 15 秒一条）和诊断输出；`recent` 表示附加转发时回显的既有错误。T2/T4/T6 已在不重启训练的情况下挂载转发，平台日志接口已验证出现实际 step/loss。所有新 580K/T2/T4/T6 启动器也自动启用转发；并行子启动器异常退出时会额外打印日志末尾。

转发使用每 run 独立锁、非阻塞写入，并随原监督进程退出，不参与训练控制。状态和自身错误分别在 `console_relay.status.json` / `console_relay.log`。真实管道附加测试和恢复故障隔离测试共 6 项通过。GHM_WAM 的运行入口使用独立 torchrun `--tee 3`，不使用这套共享检测器/自动评估监督逻辑，本次未修改。
