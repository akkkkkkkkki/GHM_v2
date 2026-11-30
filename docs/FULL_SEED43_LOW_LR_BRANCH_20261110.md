# Full seed43：保留 580k 主线，380k 另开低学习率分支

用户明确要求原 Full seed43 继续训练到 580k，并在其 380k checkpoint 上增加独立分支。当前任务不做学习率切换，也不在分支启动时停止。

| 路线 | 起止步数 | 学习率 | Batch / seed |
|---|---|---|---|
| 原 seed43 主线 | 从头训练至 580k | 沿用原 schedule，200k 后固定 5e-5 | 4×32，seed43 |
| 新低学习率分支 | 从主线的 380k 恢复至 410k | 固定 1e-5 | 4×32，seed43 |

分支保留原模型、Adam 动量、epoch 与 global_step，只调整 LR 标量、结束步数、保存间隔和输出目录。ModelCheckpoint 的旧清理记录被隔离，避免分支 keeper 引用主线文件。比较点固定为 385/390/395/400/405/410k，全部保留；keeper 另外保留 best5。

源 run：`/inspire/hdd/global_user/ky26130/outputs/genhand_full580_seed43_20261106/runs/1106_full_big_seed43_4gpu_580k_20261106_185228_816916`。

源权重：该 run 的 `checkpoints/matched_budget/step00380000.ckpt`，原监督器已配置固定保留 380k。主线任务 `job-bc75efa8-3074-4a8b-b449-cf68fad42640` 在分支取消逻辑中受显式保护。

## 自动执行

当前 CPU 的 `script.full43_low_lr_branch_trigger` 每 30 秒检查源文件。必须满足文件稳定、ZIP 完整且 checkpoint header 的 global_step 恰为 380000，才准备独立恢复文件并提交训练；此前不提交 GPU 任务。恢复时校验源文件未改写，并比较全部 tensor 存储的大小与 CRC。

沿用优先级4，在 robot-body / robot-dna 的 H100训练区、具身大模型 H200 中查询恰为四卡的规格。当前前两区没有四卡规格，具身大模型提供4×H200；触发时重新查询。若多个允许分区有四卡规格，则首个健康 worker 获胜，其余登记副本自动停止。不会改变为8×16，也不会占用八卡规格只运行四卡。

提交记录按分区持久化。API 创建结果不确定时只查询精确匹配的任务，不盲目重复创建。队列控制器只允许停止本分支登记且身份完全匹配的副本。

CPU observer 和 watcher/keeper 自动启动。模型推理与评分运行在当前 CPU，复用 Full seed42 低学习率复测的冻结输入；official-v7/common70、17,569 有效手帧，相机和 native C0 指标分别保存。训练 worker 上的 watcher 仅等待 CPU 报告。

入口：`train_sh/1110_full_seed43_low_lr_from380k_410k.sh`。

配置：`conf/experiment/1110_full_seed43_low_lr_from380k_410k.yaml`。从源 run 的完整配置复制，启动器严格验证差异，不混入之后增加的默认参数。

运行数据先写共享全局目录：`/inspire/hdd/global_user/ky26130/outputs/genhand_full43_low_lr380_410_shared_20261110`；控制器非删除式同步到 `/inspire/qb-ilm2/project/robot-body/public/qiuyang/genhand_full43_low_lr380_410_20261110`，包括完整稳定的 ckpt。

## 状态与验收

所有触发、提交及监控记录位于 `outputs/low_lr_full43_submission_20261110/queue_race/`：

- `trigger_process.json`、`trigger_status.json`：当前 CPU 监听进程和触发状态。
- `manifest.json`、`controller_status.json`：仅本分支的队列副本及胜出任务。
- `cpu_eval_status.json`：CPU 评测状态，任务提交时开始生成。
- `body_mirror_status.json`：向 body/public 的同步状态，队列胜出后开始生成。

未来查询实验结果同时读取 `conf/experiment_tracking_20261107.json` 的 `full_seed43_low_lr_branch`。等待源权重时应报告 waiting，而非训练失败或已经排队。

已验证配置 dry-run、CPU 检查和四卡 H200 的平台提交 dry-run；未创建 GPU 任务。8 项 CPU 测试覆盖恢复后实际 LR、模型/Adam/进度保留、错误起点拒绝、完整稳定380k文件判定、源文件缺失不提交、主线取消保护、互斥胜出、重复/不确定提交的去重。

主要论文比较固定在410k，报告两次运行的 mean±std 时注明 n=2。seed42 的历史路线为8×16，seed43 为4×32，不能把两次运行的差异全部归因于 seed。385–410k 六个 checkpoint 用于展示轨迹，不作为六个独立样本。
