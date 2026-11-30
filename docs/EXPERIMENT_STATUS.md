# GenHand 实验与核心结果

**当前监控约定（2026-11-07）：**以 [experiment_tracking_20261107.json](../conf/experiment_tracking_20261107.json) 为准。T2/data25 已由用户停止、停用，不自动恢复；每次结果查询包含 HOT3D A/B/C 的训练状态和 official-v7 eval，见 [HOT3D 对照说明](HOT3D_ONLY_ABLATION_20261107.md)。以下 09-04 内容为历史记录，不代表当前运行状态。

## T7 consistency 更新表（2026-11-11 16:53 UTC）

qzcli 的任务状态、平台日志及实时共享日志确认：**新 MLP8 配对实验尚未到 580K，当前共同完成评测的最新步数为 390K。** 下列训练步数为日志已观测到的下界；loss 为最后一条控制台训练 loss，不是跨模型可直接比较的评测指标。

| 实验 | 平台状态 | 已观测 step | 最新完整评测 | train loss / epoch loss |
|---|---|---:|---:|---:|
| w/ consistency，Full seed43 | running | 396,781 | 390,000 | 0.00745 / 0.01040 |
| w/o consistency，seed42 | running | 391,916 | 390,000 | 0.00861 / 0.00985 |
| w/o consistency，seed43 | running | 390,601 | 390,000 | 0.00844 / 0.00971 |

T7 口径：HOT3D official-v7 common70，双手 17,569 valid hand-frames。W/WA 取 `native_world_common70.json → scopes.both.ours_native_c0`；不能用 camera 报告中经过逐帧 GT 外参变换的 W/WA 代替。MPJPE、W、WA、PA 单位为 mm；Accel. 为 m/s²；均越低越好。

**相机条件补充核对：本次新 seed 的自动评测以 GT 相机轨迹作为模型输入。** `relative_c0_pose` 启用，w/wo seed43 各 70 份预测 metadata 均没有 ViPE trajectory override。native-world 仅表示直接解码预测轨迹、没有用逐帧 GT 外参事后转换预测；不表示模型没有接收 GT 相机条件。

这与论文 Table 2 的 C0 rollout（ViPE 输入、16,914 共同 hand-frames、实际 step520750，41.49 / 19.23）不同，不能将新 seed 的 39.80 / 17.88 解读为超过论文主表。T2 的 Cam2World 为 38.05 / 14.17，数值也低于本次新 seed；该行采用 step450000 camera 预测和 ViPE 输出投影，模型输入仍为 GT 相机条件。T2 LaTeX 末尾“both rows450k”的旧注释与当前 C0 rollout 数值来源不一致，来源应以 epoch24/520750 的原始报告为准。

可比性更接近的参考：在 **GT 相机输入 + 17,569 hand-frames + native C0** 口径下，旧 Full epoch24/520750 是 **39.57 / 18.72**，新 Full seed43/390K 是 **39.80 / 17.88**，即 W 略差、WA 更好；训练步数和代码仍不同，不能单独归因于 seed。相同旧 epoch24 checkpoint 在 16,914 帧上，GT 输入是 38.68 / 18.22，ViPE 输入是 41.49 / 19.23，说明相机条件本身会影响该比较。详见 [T2 口径审计](../../outputs/t7_consistency_update_20261111/t2_protocol_audit.json)。

| 比较 | Step | Setting | Camera MPJPE | Native W | Native WA | PA-MPJPE | Accel. |
|---|---:|---|---:|---:|---:|---:|---:|
| 论文原 T7，MLP4 | 440K | w/o consistency | 19.70 | 53.51 | 25.15 | 5.67 | 4.70 |
| 论文原 T7，MLP4 | 440K | w/ consistency | 19.27 | 43.40 | 18.82 | 5.74 | 4.97 |
| 新配对 seed43，MLP8 | 390K | w/o consistency | 19.96 | 45.95 | 21.52 | 5.85 | 5.29 |
| 新配对 seed43，MLP8 | 390K | w/ consistency | 20.14 | 39.80 | 17.88 | 5.84 | 5.36 |
| seed42，历史代码差异 | 390K | w/o consistency | 19.51 | 44.66 | 19.72 | 5.61 | 5.13 |
| seed42，历史代码差异 | 390K | w/ consistency | 19.26 | 41.79 | 18.72 | 5.77 | 5.33 |

新 seed43 配对的已保存配置仅两项 consistency 权重和输出目录不同，记录的训练代码指纹相同。390K 的 W 降低 **6.15 mm（13.37%）**，WA 降低 **3.63 mm（16.88%）**；camera MPJPE 增加 0.18 mm（0.89%），PA 降低 0.016 mm，Accel. 增加 0.074 m/s²。当前证据支持 native-world 收益，不能概括为所有指标均改善。两份评测均完整覆盖 70 clips，逐序列有效帧及加速度三元组数量一致。这是一对训练 seed 的中期结果，不代表多 seed 显著性结论。

seed42 的 W/WA 降幅为 6.41% / 5.09%，但 w/ 来自历史 Full，训练代码指纹不同，因此单独列出，不把它与新 seed43 合并成严格控制的双 seed 方差。

**历史 580K 结果确实存在，但不是匹配的 consistency 消融：**w/o 是 MLP4，指标为 19.48 / 50.53 / 24.26 / 5.71 / 4.73；w/ Full seed42 是 MLP8，指标为 18.19 / 39.75 / 18.06 / 5.56 / 4.68，顺序同上。原 T7 的 MLP4 w/ 只有到 440K 的完整评测。不能用 MLP4 w/o 与 MLP8 Full 的差值声称纯 consistency 收益。

更新表与完整来源已保存：[CSV](../../outputs/t7_consistency_update_20261111/metrics.csv)、[390K seed43 LaTeX 表](../../outputs/t7_consistency_update_20261111/t7_390k_seed43.tex)、[原始精度、来源哈希及审计](../../outputs/t7_consistency_update_20261111/summary.json)。论文正文 T7 仍保留原 440K 表；新表明确标注 390K interim，未填入尚不存在的匹配 580K 数字。

监控附注：三组 watcher 已完成 390K，未见待补评测；两个 w/o keeper 仍有旧候选反复 capture/prune 日志，此次未修改训练或 keeper。qzcli worker exec 返回 SSLEOFError，但 list/logs 可用，上述步数来自持续更新的共享日志。

HOT3D A/B/C 的平台任务均已成功完成 150K，official-v7 均 70/70：camera MPJPE / PA 分别为 **26.09 / 7.91、26.46 / 8.05、26.47 / 7.94**；最后控制台 train loss 分别为 **0.000707、0.000813、0.00127**。同 150K Full seed42 为 **21.34 / 6.07**，Full seed43 为 **21.53 / 5.86**。以上最新状态与下文 09-04 历史记录分开使用。

---

更新：2026-09-04，范围仅限 `/inspire/hdd/global_user/ky26130/gen_hand` main 工作树。  
常用命令见 [EVAL_PLAYBOOK.md](EVAL_PLAYBOOK.md)。

## 最近的尝试

| 实验 | 主要改动 | 当前状态 |
|---|---|---|
| `0902_add_hot3d_raw_refit` | corrected HOT3D raw split + legacy beta refit | epoch54，val total 1145.3031；当前 120-frame 主线候选 |
| `0903_add_hot3d_raw_refit_sliding10` | 所有 source 使用 120-frame、stride-10 window；EgoDex text 每 epoch 取 37% | epoch04，结果仍早期 |
| `0903_add_hot3d_raw_refit_sliding10_xperience` | 增加 Xperience native 20 FPS；YOLO temporal feature + native-depth scene | recovery step40000，结果仍早期 |
| full-image PRoPE | full-image condition、loss rebalance、parameter-Jacobian 诊断、DINO cache | fresh epoch03/04 较弱；cache 尚未完成，不作最终结论 |

## Main reconstruction：HOT3D common70

协议：固定 70 clips，shared HaWoR-YOLO frame mask，双手共 17,569 valid hand-frames。W/WA 单位为 mm，越低越好。

| checkpoint | W | WA | PA-MPJPE | camera MPJPE |
|---|---:|---:|---:|---:|
| HandFlow | **44.02** | **16.39** | **5.53** | **22.76** |
| 0901 raw（09-02 run）epoch29 | **50.42** | **22.92** | 6.57 | 26.36 |
| 0901 raw（09-01 run）epoch49 | 52.49 | 24.11 | **6.26** | 26.50 |
| 0830 relative-C0 epoch129 | 55.35 | 26.35 | 6.50 | 28.31 |
| 0902 raw/refit epoch54 | 55.49 | 23.86 | 6.50 | 30.38 |
| 0903 sliding10 epoch04 | 67.21 | 30.54 | 7.07 | 32.04 |
| 0903 sliding10 + Xperience step40000 | 66.98 | 31.55 | 7.23 | 30.61 |
| full-image PRoPE epoch03 | 162.21 | 77.67 | 11.24 | 58.15 |

核心结论：

- GenHand 最低 W/WA 都来自 `0901_add_hot3d_raw_20260902_012138` epoch29：50.42/22.92 mm。
- 最低 PA-MPJPE 来自 `0901_add_hot3d_raw_20260901_082703` epoch49：6.26 mm；该 checkpoint 的 W/WA 为 52.49/24.11 mm。
- 没有一个 checkpoint 同时取得 W、WA、PA 三项最优。0902 epoch54 相比 0830 的 WA 有改善，但不是全局最佳。
- 当前已评测的 GenHand checkpoint 尚未超过 HandFlow 的 W/WA。
- 0903 和 PRoPE 都是早期 checkpoint，暂不据此判断方案上限。

W 使用每手每序列前两个 valid frames 拟合 Sim(3)，WA 使用全部 valid frames 拟合。当前主比较是 Ours native C0 对 HandFlow `joints_cam + predicted ViPE c2w`。两边 camera-motion source 不同，因此不能称为 camera-source-controlled comparison。

报告目录：`/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/reports`。

## Infill

以下是已有 epoch99 cache 的右手共同 gaps 结果，并未用当前 0902/0903 checkpoint 重跑：

| 最大 gap | segments | Ours bidirectional W / WA | HaWoR end-to-end W / WA |
|---:|---:|---:|---:|
| 15 | 49 | **29.24 / 17.98** | 33.06 / 22.02 |
| 30 | 65 | **44.49 / 26.31** | 45.26 / 27.63 |
| 60 | 75 | 53.77 / **29.00** | **52.51** / 29.57 |

HaWoR oracle-infiller 使用 oracle anchors，不与 end-to-end 主结果并列。当前 infill 脚本内置的 epoch99 checkpoint 已不存在，新评测必须显式传 checkpoint。

## Generation

现有可引用结果来自 epoch179 frozen rollouts：HoloAssist task test、contact/no-oracle-wrist、12 conditions、每个 condition 20 rollouts。

| metric | GenHand | LatentAct |
|---|---:|---:|
| best-of-20 trajectory DTW (mm) | **57.81** | 176.70 |
| mean-rollout trajectory DTW (mm) | **108.26** | 187.60 |
| object-distance curve MAE (mm) | **53.37** | 103.50 |
| closest contact orientation (deg) | **35.45** | 81.49 |
| acceleration mean (m/s²) | 5.22 | **0.34** |
| trajectory diversity (mm) | **82.52** | 22.55 |

这个协议下 GenHand 的轨迹、接近物体、contact orientation 和多样性更好，LatentAct 更平滑。不同 condition protocol 的 generation 报告不能混用；contact/no-oracle-wrist 比较 GenHand 与 LatentAct，oracle-wrist 比较 GenHand 与 Hand-MDM。

## 待确认

- 默认 checkpoint 是采用 W/WA 最优的 0901 epoch29，还是 PA 最优的 0901 epoch49。
- 是否修改 infill 和 reconstruction wrapper 中已经过时的默认 checkpoint/sidecar。
