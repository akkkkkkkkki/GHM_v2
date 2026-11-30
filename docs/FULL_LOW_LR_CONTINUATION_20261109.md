# 旧 Full 的低学习率续训

用户选择先继续观察 regression-only，并另开旧 Full 的低学习率续训分支，检验后期误差和 checkpoint 间波动能否减小。

## 实验设置

| 项目 | 设置 |
| --- | --- |
| 源模型 | 旧 Full seed42，`0917_xperience_holoassist_full_big_no_latentact_20260917_171017` |
| 源 checkpoint | `checkpoints/diversity_pinned/step00380000.ckpt` |
| 训练区间 | 380k → 410k，总计新增 30k updates |
| 学习率 | 固定 `1e-5`；旧轨迹在 200k 后固定 `5e-5` |
| 优化器恢复 | 保留 Adam 动量、模型参数、epoch 和 global_step，仅调整学习率相关标量 |
| Batch / seed | 8 × 16，accumulation=1，seed42 |
| 数据和训练模式 | 原 Full 多来源数据、regression + diffusion、原条件与 mask 设置 |
| 评测 | official-v7/common70，regression 推理；385/390/395/400/405/410k |
| 保留 | keeper best5，另外固定保留全部六个比较点 |
| 输出位置 | `/inspire/qb-ilm2/project/robot-body/public/qiuyang/genhand_full_low_lr380_410_20261109` |
| 全局目录入口 | `/inspire/hdd/global_user/ky26130/outputs/genhand_full_low_lr380_410_20261109` |

入口：`train_sh/1109_full_big_low_lr_from380k_410k.sh`。训练、watcher、keeper 由同一个 launcher 管理。启动时检测 GPU / YOLO 环境，复用既有数据缓存，训练输出同步到控制台。

配置：`conf/experiment/1109_full_big_low_lr_from380k_410k.yaml`。配置加载器将它作为冻结的完整配置处理；launcher 校验其与旧 Full 参考配置的差异仅涉及学习率、目标步数、checkpoint 频率和输出目录。

## 提交记录

- 任务：`ghm-full-low-lr380-410-1109`
- Job ID：`job-f6ddcc7f-4b03-40f5-8f47-6095337b7425`
- [平台任务](https://qz.sii.edu.cn/jobs/distributedTrainingDetail/job-f6ddcc7f-4b03-40f5-8f47-6095337b7425?spaceId=ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6)
- 分布式训练空间，robot-body，单机 8 × H100。
- 2026-11-09 15:33 UTC 首次检查：`job_queuing`，尚未开始训练。调度事件提示可用节点 CPU / 内存不足。
- 提交记录：`/inspire/hdd/global_user/ky26130/outputs/low_lr_full_submission_20261109/`。
- 后续以输出目录的 `active_job.json`、`active_run.json` 和平台实时状态为准。

## 项目队列与实际启动（2026-11-09 最终设置）

按用户最新要求使用 **优先级 4**，在 robot-body / robot-dna 的 H100 训练区和具身大模型专项空间的 H200 各排一份。平台将优先级 4 显示为 `NORMAL`（存储值 20），高于之前的 LOW；没有擅自设置成 10。

| 项目与资源 | Job ID | 已核实状态 |
| --- | --- | --- |
| robot-body / H100训练区 | `job-af748d2b-1885-4532-aff5-8ee5a4c41862` | 自动停止 |
| robot-dna / H100训练区 | `job-a1d1d184-1f6a-4aed-9fae-1aa4e2ea98a3` | 胜出，运行中 |
| 具身大模型 / H200 | `job-ee6980ab-7699-4a9b-8a5d-1535cee222d6` | 自动停止 |

[实际训练任务](https://qz.sii.edu.cn/jobs/distributedTrainingDetail/job-a1d1d184-1f6a-4aed-9fae-1aa4e2ea98a3?spaceId=ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6)。16:18 UTC 通过挂载、数据目录及八张 H100 的检测器 GPU 运行检查，进入训练启动流程。须读取训练 step 后才确认已经反传。

此前误排到开发区及其他 H200 训练区的五个副本，以及最初优先级 3 的任务，均已确认停止；不再恢复。早先六分区清单仅归档在 `manifest_superseded_compute_groups.json`。

入口 `script.full_low_lr_queue_race worker` 在启动训练前通过全局共享目录的原子 `mkdir` 选出唯一 worker。CPU 监控核对 job ID、workspace、project、任务名和完整命令后，自动停止其余登记副本。选择记录永久保留，不手工删除来重复启动训练。

DNA 容器不挂载真实 robot-body/public，因此此任务的输出路径在该容器中单独链接到 `/inspire/hdd/global_user/ky26130/outputs/genhand_full_low_lr380_410_shared_20261109`。CPU 监控把日志、配置、评测及完整稳定 checkpoint 非删除式同步到原 robot-body/public 输出目录；已验证首次镜像成功。这不是写进容器临时 overlay。初始化 checkpoint 已提前复制到全局目录；恢复不要求 DNA 读取旧 body 归档。

队列、互斥和同步记录位于 `/inspire/hdd/global_user/ky26130/outputs/low_lr_full_submission_20261109/queue_race/`：`manifest.json`、`controller_status.json`、`winner/selection.json`、`body_mirror_status.json`。监控凭据沿用持久 qzcli 配置。

## 已完成的检查

- 包装脚本语法、配置 dry-run、训练 / watcher / keeper 参数解析通过。
- 4 项 CPU 单元测试通过：状态保留、优化器和 scheduler 恢复后实际学习率、序列化 tensor 存储字节保留、错误起始步数拒绝。
- 已准备独立初始化 checkpoint。源与副本全部 tensor 存储的大小及 CRC 多重集一致；源文件未修改。
- 初始化审计：输出目录的 `initialization/migration.json`。旧 checkpoint 的回调记录归档到非恢复字段，避免新任务的 checkpoint 清理器引用旧任务文件。
- 排队期间尚不能确认 GPU 训练、实际训练日志中的 LR 或新 eval；需任务启动后检查。

## 如何判断结果

当前 380k 的 common70 MPJPE：旧 Full **19.2533 mm**，新 regression-only **21.4709 mm**。这两个结果属于原训练轨迹，不是本次低学习率实验的收益。

记录 385–410k 全部六个评测点，观察区间平均误差、范围和趋势，避免只挑最低点。与旧 Full 在相同步数且已有评测的 checkpoint 比较；缺少的旧点明确留空。

本次只续训旧 Full，regression-only 继续原训练。低学习率结果是优化设置探索；如要在论文中归因于 dual-mode，应为 regression-only 提供相同续训设置的对照。当前也没有从同一 380k checkpoint 重新启动 `5e-5` 对照；与旧历史轨迹比较仍可能受到恢复后的随机数、数据次序和代码环境差异影响，不能仅凭更低的单点误差断言学习率消除了波动。
