# HOT3D common70 reconstruction: CFG and DDIM steps

固定 `0912_xperience_holoassist_mlp8_20260912_230302` 的
`auto_eval/best_keeper_official_v7/candidates/step00350000.ckpt`。
使用它现有 common70 评测的 `inputs/detector/sample.pt`，共 70 个序列、10,500 帧。
计分沿用 `rescore_hot3d333_official_v7.py`，统一 official-v7 GT 和 shared-detector 有效手帧。
不同 CFG、步数和种子共用相同输入、相机条件和 GT。

现有该 checkpoint 的 official-v7 regression 报告为 MPJPE 19.8177 mm、
PA-MPJPE 5.6442 mm。这是历史参照；本次脚本重新运行 regression，避免把旧代码结果
直接混入新消融。现阶段尚无本次 CFG 消融的模型推理结果。

## 代码诊断

- `model/hand_diffusion.py::_forward_loss` 的 regression 使用 t=999，
  `regression_input_type=normal`，评测噪声由 CPU generator 的 seed=17 固定，直接预测 x0。
  它有专门的 regression 训练目标。
- 同文件 `forward_test` 的 CFG 开关实际也用于 reconstruction。
  `model/network/cfg_sampler.py` 对返回的每个字段应用
  `unconditional + scale * (conditional - unconditional)`；包含相机辅助输出。
  CFG=1 恢复 conditional 输出；当前包装器仍计算两个分支，因此不能把 CFG=1 的
  每个采样步计作一次网络前向。
- 该 checkpoint 保存 CFG=2；`cfg_consistent_uncond_features` 默认为 false。
  `model/gen_hand.py::create_condition_mask` 的旧路径会保留 unconditional 特征值，
  同时将相应存在标志清零。CFG 外推可能放大这个分支的问题，是否为主要退化来源需要实测。
- `space_timesteps(1000, "1")` 返回 `{0}`。现有 DDIM-1 将纯噪声交给 t=0，
  与该时刻训练输入近乎干净的运动不匹配；regression 则使用 t=999。
  这个问题解释了为什么旧 DDIM-1 不能充当 regression 等价基线，不能据此解释多步结果。
- 多步 diffusion 每一步都重新预测 x0，之后按照 DDIM 更新继续采样，
  并非围绕 regression 输出优化重建误差。即使去除 CFG 外推，也不保证随步数增加而改善
  MPJPE；训练噪声与推理中间状态的差异是消融后仍需区分的候选原因。

## 消融与运行

入口：`script/eval_metrics/eval_common70_cfg_ddim.py`。
默认 regression + CFG={1,2} × steps={1,2,5,10,25,50,100}，
另加 CFG={1,2} 的旧 t=0 单步对照，共 17 个配置。
主表单步使用 t=999；所有多步保持原始 respacing 规则。原有调用的单步行为保持不变。

默认 diffusion base seed=1234，每条序列使用 `(base_seed + seq) % 2**31`，
在所有 CFG/步数组合间配对。Regression 使用原有 seed=17，因而
CFG=1、t=999 单步与 regression 仍有输入噪声差异，不能声称二者严格等价。
这是单种子诊断；跨种子验证可指定 `--seeds 1234 2345 3456`，并用独立输出目录保存。

在仓库根目录、genmo 环境执行：

```bash
python script/eval_metrics/eval_common70_cfg_ddim.py dry-run
CUDA_VISIBLE_DEVICES=7 python script/eval_metrics/eval_common70_cfg_ddim.py all
```

GPU 编号按实际可用资源选择。脚本也支持 `infer`、`score`、`summary` 分阶段执行。
`--device` 控制推理设备，`--metric-device` 控制计分设备，默认 cuda / cpu。
未启动 GPU 模型推理，遵循仓库 `AGENT.md` 的重计算由用户执行约定。

输出统一保存在 `ccfa-workfiles/experiments/hot3d-common70-cfg-ddim/`：

- `manifest.json`：checkpoint/config/输入签名、代码指纹、序列选择、实际采样时间步。
- `predictions/<variant>/seq_N/`：预测、输入副本和精确缓存身份；可恢复中断推理。
- `metrics/<variant>/ours_common70.json`：official-v7 指标及左右手、逐序列结果。
- `summary.json`、`summary.md`：所有配置的 MPJPE、Root MPJPE、PA-MPJPE、W/WA-MPJPE、加速度误差。

验收要求：所有配置完成 70/70；逐序列有效计分手帧一致；CFG 和 timestep 可从
manifest 与每个预测的元数据核对；输出均为有限值。只有满足这些条件才输出完整汇总。
若 CFG=1 在相同步数下明显改善，则支持 CFG 外推造成部分损失；若 CFG=1 仍随步数
退化，则 CFG 不能独立解释现象。
