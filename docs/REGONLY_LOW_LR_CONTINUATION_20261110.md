# Regression-only：与 Full 匹配的低学习率续训

两组分别从各自的 380k checkpoint 恢复，各新增 30k updates，结束于 410k。不能把已经训练到约 480k 的 regression-only 权重当作这个分支的起点。

| 项目 | 设置 |
|---|---|
| 源 run | `1106_full_big_regression_only_580k_20261106_233553_596614` |
| 源权重 | `checkpoints/matched_budget/step00380000.ckpt` |
| 学习率 | 固定 `1e-5`，与 Full 低学习率续训相同 |
| 恢复状态 | 保留模型、Adam 动量、epoch、global_step；修改 LR 标量并隔离旧 checkpoint 回调 |
| Batch / seed | 8 GPUs × 16，accumulation=1，seed42 |
| 数据、mask、目标 | 沿用该 reg-only run 的冻结配置；训练模式为 regression-only |
| 比较点 | 385 / 390 / 395 / 400 / 405 / 410k，全部固定保留 |
| Keeper | best5，另加六个固定比较点；自动启动 |
| 评测 | 当前 CPU 自动评测；Full 复测使用的同一批冻结输入；official-v7/common70，17,569 有效手帧；相机与 native C0 指标分别保存 |
| 排队 | 优先级4，robot-body / robot-dna H100训练区、具身大模型 H200；单机八卡，首个健康 worker 胜出，自动停止登记的其他副本 |

入口：`train_sh/1110_regonly_low_lr_from380k_410k.sh`。

训练配置：`conf/experiment/1110_regonly_low_lr_from380k_410k.yaml`，从源 run 的完整配置复制；加载时绕过后续增加的默认配置。启动器逐项验证配置差异仅为 LR、结束步数、checkpoint 频率和输出目录。

训练输出先写共享全局目录：
`/inspire/hdd/global_user/ky26130/outputs/genhand_regonly_low_lr380_410_shared_20261110`。

CPU 控制器自动非删除式同步到：
`/inspire/qb-ilm2/project/robot-body/public/qiuyang/genhand_regonly_low_lr380_410_20261110`。

三个分区使用同一个共享输出目录，不依赖 DNA 直接挂载 body/public。同步保留完整稳定权重；原 regression-only 580k 训练继续运行，源权重不修改。

CPU observer 在提交时自动启动，读取固定保留的 checkpoint，写入该 run 的 `auto_eval/official_v7/step_*/ours_common70.json`、`native_world_common70.json` 和 keeper metrics。训练机器上的 watcher 仅等待 CPU 结果，不运行检测器或模型评测。输入复用 `outputs/full_low_lr_matched_eval_20261110/manifest.json` 中经过 SHA256 校验的样本，避免重建检测结果导致有效帧变化。

状态记录：`outputs/low_lr_regonly_submission_20261110/queue_race/manifest.json`、`controller_status.json`、`cpu_eval_status.json`、`body_mirror_status.json`。具体 job ID、胜出分区和训练状态以实时记录及 `conf/experiment_tracking_20261107.json` 为准。

恢复审计为输出目录的 `initialization/migration.json`：global_step=380000，两个参数组 LR=1e-5，模型/优化器 2,571 个 tensor 存储的大小和 CRC 多重集一致。配置 dry-run、脚本语法和 CLI 检查通过；运行时还需核对实际 TensorBoard LR 和 step。

论文中应比较两组低学习率续训的相同步数结果，也保留两组原来的 5e-5 历史轨迹。相同起始步数不等于相同模型权重，两组分别继承各自训练到 380k 的状态。此设置补齐低学习率预算对照，但不是多 seed 方差实验，也不是从同一 checkpoint 重启的 5e-5 对照。
