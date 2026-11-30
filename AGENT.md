仓库隔离与执行约定（v2 强制规则）：
- 当前仓库为重构主线版 `/inspire/hdd/global_user/ky26130/gen_hand_v2`；旧目录 `/inspire/hdd/global_user/ky26130/gen_hand` 仅作历史冻结对照，严禁在操作 v2 时混用或修改旧目录代码。
- `genmo` 环境中已移除全局 `pip install -e` 绑定（严禁对 v1 或 v2 重新执行 `pip install -e`，防止跨目录静默串仓）。
- 运行任何 Python 命令前必须先 `cd /inspire/hdd/global_user/ky26130/gen_hand_v2`（或显式传入 `PYTHONPATH=/inspire/hdd/global_user/ky26130/gen_hand_v2`）；`model`、`dataset`、`training` 入口内置了防串仓检查，混入 v1 路径会立即抛错拦截。

不确定就问，别猜。 
没要求的不写。 
只改被要求的部分。
给验收标准，别给步骤。 

重代码不要自己跑，给脚本给我跑。一些轻量检查命令你就自己跑了。

conda环境：
模型相关用genmo
如果是encode hamer的话就用handflow

执行位置约定（用户 2026-11-09 明确纠正）：评测在当前 CPU 机器上实际运行，不要自行提交 GPU 评测任务。只有用户明确要求启动训练时才提交 GPU 队列；除非用户后续另行授权，不以加速评测为由占用 GPU。当前低学习率续训采用用户指定优先级 4：robot-body 和 robot-dna 的 H100 训练区，以及具身大模型的 H200，首个成功启动后自动停止其他副本。

文本注入实验约定（用户 2026-11-08 最新澄清，取代此前强制加 GRAB 的理解）：目标是改进文本条件注入机制，在用户正常使用的 gen_hand 原多来源数据上验证；当前不加入 GRAB。架构对照保持原数据、采样、训练目标及条件屏蔽相同，只改变文本注入。不要把工作替换成 GRAB 数据适配、动作过采样或四样本过拟合。已停止的 GRAB 纯训和混训均不自动恢复。以后若用户明确要求加入 GRAB，必须与原训练集混训，GRAB 的特殊屏蔽只作用于 GRAB。

短 action 文本 following 微调约定（用户 2026-11-09 最新纠正）：新增的短 action 微调数据本身也必须同时训练 regression + diffusion，两项损失均参与反传；原数据也保留双模式混训。不能把“仅原数据双模式、新数据仅 diffusion”当作满足要求。主要评估必须提供真实首帧 MANO0，并在相同 MANO0、场景、长度和噪声下换文本；无 MANO0 的诊断不能替代该目标。短分支训练 MANO0 dropout 暂保留 50%。旧 1109_hot3d_short_action_mixed_5k 属于新增数据仅 diffusion 的历史版本，后续使用 dual_mixed 版本。


如果要修改config没有特殊说明，都是复制一份修改新的，然后写对应脚训练脚本，模仿已有的写。写完之后dry run检查一下是否加载的是对应的exp

实验监控约定（用户 2026-11-07 明确要求）：每次查询训练/实验结果先读 `conf/experiment_tracking_20261107.json`。T2/data25 已由用户停止并停用，不要自动恢复、重新提交或列入待完成训练。默认结果汇报加入 HOT3D A/B/C 三组的实时状态、steps、loss 和 `auto_eval/official_v7/step_*/ours_common70.json`，并与相同步数的 Full 对比。排队或未产出 eval 要明确标注；旧 T2 结果仅作历史记录。详见 `docs/HOT3D_ONLY_ABLATION_20261107.md`。

FiLM 文本注入验收约定（用户 2026-11-23 明确）：主要目标是改善 text following。分段 FiLM 与全局 FiLM 都是候选实现，以动作是否正确遵循文本判定效果；时间边界响应仅作辅助诊断，不作为额外的主要目标。训练 loss 降低或输出变化不能替代 text following 验收。

qzcli 使用约定（2026-11-23）：新版入口为 `/inspire/hdd/global_user/ky26130/.local/bin/qzcli`，Python API 使用同目录 `qzcli-python`，环境脚本为 `/inspire/hdd/global_user/ky26130/.config/qzcli/env.sh`。安装与 Python 运行时、状态均位于 global_user；OAuth 按主机隔离，保活脚本不自动执行交互登录或绕过二次验证。旧 `.local/tools/qzcli_tool` 保留作历史副本，不再作为新任务的默认入口。

GPU 资源与吞吐约定（用户 2026-11-23 最新纠正）：用多少卡申请多少卡，不为保持旧优先级而申请闲置 GPU。FiLM 三组优先各用一个单卡任务；若单卡规格只支持低优先级，就使用该规格允许的低优先级。优先增大真实 microbatch、减少梯度累积，并在队列 GPU 上测显存余量与训练吞吐；三组采用相同 batch/损失设置。监测 GPU 利用率，遵守平台连续 3 小时低于 40% 自动回收规则，不使用空转计算抬利用率。评测仍只在当前 CPU 主机运行。

优先级约定更新（用户 2026-11-25 明确纠正，覆盖上段允许降为低优先级的做法）：训练应使用优先级 4，不再自行降为 1。仍坚持用多少 GPU 申请多少 GPU。平台核验显示，body/dna 的 H100 训练区单卡仅允许 LOW，但 H100 开发区 `lcg-71b971a7-5bdd-4798-b5ba-08f1eabde49e` 允许分布式训练任务，其单卡规格 `79fe954a-be92-4772-ac0b-94ad8a79b7bb` 支持优先级 4；当前单卡迁移采用后者。具身大模型 H200 保留单卡、优先级 4。后续提交仍核验实时规格及平台返回档位。
