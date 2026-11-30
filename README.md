# GENHAND v2

`gen_hand_v2` 是从 `/inspire/hdd/global_user/ky26130/gen_hand`（v1）无损重构出的模块化主线版本。原仓库保持原样不动作为历史对照基线；本仓库在不改变任何 Checkpoint `state_dict` 键名、模型结构与数值逻辑的前提下，完成了核心模块解耦、在线/离线数据分离、配置扁平化与评测脚本收敛。

---

## 目录结构

```text
/inspire/hdd/global_user/ky26130/gen_hand_v2
├── assets/
│   ├── norm_stats/            # 纳入版本管理的 MANO / pred_cam 归一化参数（原藏于 v1/tmp/）
│   └── mano_v1_2, ...         # 指向大体积只读静态资产的软链接
├── conf/
│   ├── config.yaml            # 基础全局配置
│   ├── config.local.yaml.example # 机器本地路径覆盖模板
│   ├── experiment/            # 扁平化后的核心主线实验配置（消除原 27 层继承链）
│   │   ├── full_big_mainline.yaml
│   │   ├── 0917_xperience_holoassist_full_big_no_latentact.yaml
│   │   └── legacy/            # 历史实验配置归档（config_loader 自动回退查找）
│   └── model/, pipeline/, denoiser/, diffusion/, encoder/, condition_mask/, ...
├── model/                     # 模块化模型层
│   ├── gen_hand.py            # 核心 LightningModule 主干（精简至约 1,500 行）
│   ├── conditioning/          # 相机相对位姿、CFG 状态、观测预处理与随机 Condition Mask 构建
│   ├── frontends/             # 在线 HaMeR / WiLoR / DA3 / Full-Image DINO 与冻结 T5 编码器
│   ├── diagnostics/           # Loss Jacobian、梯度范数与 Loss Spike 监控
│   ├── hand_pipeline.py       # 扩散与回归统一管线主干（精简至约 320 行）
│   ├── losses/                # 拆分后的 incam / global_world / consistency / anatomy_touch 损失模块
│   ├── hand_denoiser.py       # Transformer Denoiser
│   ├── hand_diffusion.py      # 扩散采样与训练调度
│   ├── mano_endecoder.py      # 双手 MANO 参数编解码
│   └── scene_encoder.py       # RGB + XYZ 场景编码器
├── dataset/                   # 在线加载与离线打包物理分离（顶层保留向后兼容重导出）
│   ├── runtime/               # 在线训练与评测：registry, h5_io, sidecars, hand_dataset, sliding_window, batching
│   └── builders/              # 离线原始数据集转 HDF5 构建器（训练期零导入）
├── training/                  # 模块化训练包（原 2,665 行 train_minimal.py 拆分）
│   ├── fingerprint.py         # 自动扫描源码目录生成确定性训练代码指纹
│   ├── callbacks.py           # 显存清理、耗时统计、梯度范数与分组梯度裁剪 Callback
│   ├── config_loader.py       # Hydra 与扁平/历史实验配置解析、CLI 参数定义
│   ├── data_builder.py        # 多源训练/验证 DataLoader 组装
│   └── runner.py              # Lightning 训练主循环
├── evaluation/                # 全套评测体系重构
│   ├── core/                  # 公共几何/相机/世界系指标、检测器前端与缓存库
│   ├── benchmarks/            # HOT3D common70、infill fair、ARCTIC/H2O 等评测模块
│   ├── runners/               # 自动评测、多样性采样与可视化运行器
│   └── cli/                   # 统一评测脚本（含合并 7 个重复脚本后的 eval_dataset.sh）
├── hand_eval/                 # 生成任务指标管线与可视化工具
├── demo/                      # 单序列推理与渲染模块
├── data_packaging/            # 离线 HDF5 打包、Sidecar 构建与归一化统计计算工具
├── script/                    # 极简向后兼容 CLI 转发层（train_minimal.py, demo.py, eval_metrics）
├── train_sh/                  # 主线训练启动脚本模板
└── tests/                     # 统一测试套件与 v1/v2 七层差分对拍验收程序
    └── verify_v1_vs_v2.py     # 双目录隔离子进程 7 层等价性验收脚本
```

---

## 常用入口命令

### 1. 运行 v1 与 v2 七层差分等价性验收
```bash
/root/miniconda3/envs/genmo/bin/python /inspire/hdd/global_user/ky26130/gen_hand_v2/tests/verify_v1_vs_v2.py
```

### 2. 运行单元测试套件
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
/root/miniconda3/envs/genmo/bin/python -m unittest discover -s tests/hand_eval -p "*_unittest.py"
/root/miniconda3/envs/genmo/bin/python -m unittest discover -s tests/eval_metrics -p "*_unittest.py"
/root/miniconda3/envs/genmo/bin/python -m unittest discover -s tests/demo -p "*_unittest.py"
```

### 3. 主线训练与预检（Dry-Run）
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
DRY_RUN=1 bash /inspire/hdd/global_user/ky26130/gen_hand_v2/train_sh/train_full_big_mainline.sh
```

### 4. 单序列与数据集批量评测
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
# 单序列评测
bash /inspire/hdd/global_user/ky26130/gen_hand_v2/evaluate_ckpt.sh --ckpt-path /path/to/step.ckpt --dataset hot3d --split test --seq 0 --dry-run

# 按数据集批量评测（统一入口，支持 arctic / dexycb / hoi4d / hot3d / oakink1 / oakink2clip / taco）
bash /inspire/hdd/global_user/ky26130/gen_hand_v2/evaluation/cli/eval_dataset.sh --dataset hot3d --dry-run
```
