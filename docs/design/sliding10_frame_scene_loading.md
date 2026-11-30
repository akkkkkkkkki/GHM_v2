# Sliding10 窗口首帧 scene 接入（2026-09-06）

## 新行为

每个 120 帧 / stride=10 的训练窗口（含短序列、末尾补窗），读取**该窗口首帧**的 RGB 和米制 XYZ。不是给一个窗口加载 120 份 scene，也不再复用完整序列第零帧的场景。

- XP：`xperience_native_depth_frames_v1`，由 action manifest 映射 package → action 内窗口起点 → episode 的原始帧和 H5 行。
- HOI4D：`hoi4d_native_depth_frames_v1`，base sequence + 原序列相对起点。
- EgoDex、ARCTIC、TACO、OakInk2（含 validall）、SHOW3D、HOT3D legacy：`sliding10_da3_frames_v1` 的 effective 清单。
- HOT3D raw：保留已经匹配的 120 帧静态 sidecar；新入口会检查它没有非零局部起点，绝不与 legacy HOT3D 共用缓存。
- 验证集沿用旧读取方式，不拿 train sidecar 给 val/test 使用。

新入口不改模型、loss 权重、学习率、梯度裁剪、文本/重建配比、EgoDex 采样率或随机条件 dropout。两个新实验分别继承此前 XP/no-SHOW3D 版和无 XP 版的完整设置；无 XP 版仍保留原来的 SHOW3D 两条源。

## 异常窗口：不参与训练

按用户要求，构造 `SlidingWindowHandDataset.windows` 时过滤，随后才创建 sampler、计算长度和 DDP batch：

- XP `reports/invalid_scenes.jsonl` 的 184 个全无效场景，对应 184 个 action 窗口，整个窗口不采样，不再保留手部监督但关闭 scene。
- XP 另对 native depth 做 `>100 m` 全量审计。任何一个像素严格大于 100 m，引用该 scene 的训练窗口都会以 `depth_over_100m` 原因软删除；不删除 H5，也不连带排除同 action 的正常窗口。2026-09-12 的全量结果为 2,490,635 张 scene 中 73,766 张异常，展开为 73,899 个训练窗口引用；加上前述 184 个全无效窗口，实际保留 2,421,486 / 2,495,569 个 XP 窗口。
- HOI4D `gt_diagnostic_outliers.json` 标出的 6 个 `(base_seq_id, source_relative_start)`：`634/0`、`659/0`、`661/10`、`847/60`、`1163/0`、`1163/10`。过滤所有引用这些起点的文本/recon 视图；不删除同序列的其他正常窗口。
- 缺失/空缓存文件、manifest 中没有该起点的窗口也不会被采样，启动日志单独统计原因。全部窗口被排除则拒绝启动。
- 已经批准排除的 TACO seq_7046 继续遵守 `.excluded_packages.json`，不复活该序列。

完整训练视图的实际排除数量（不同视图可能引用同一场景）由 `[sliding-scene]` 日志和 preflight 报告记录。HOI4D 文本视图排除 5 个窗口、recon 排除 3 个窗口，共 8 个训练样本引用这 6 个场景起点。它们仍是 GT/深度粗诊断，并非已证实的传感器配准失败；这里只落实用户指定的排除策略，不调整原始深度去拟合 GT。

XP 的 `max_frames=120` 表示把长 action 切成 120 帧窗口，并不删除超过 120 帧的 action。`min_frames=60` 才会在切窗前过滤短 action；depth 规则则在切窗后按每个窗口首帧过滤。

XP depth 软删除清单可重建为：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/envs/genmo/bin/python -B -u \
  script/audit_xperience_depth_outliers.py --threshold-m 100 --workers 32
```

命令只读 episode H5，写出 `reports/depth_over_100m_scenes.jsonl` 和带源 manifest/hash 绑定的 `reports/depth_over_100m_summary.json`。训练 loader 在创建 sampler 前验证这些哈希和全量计数；缺失、过期或只扫描部分数据的清单会拒绝加载。

缓存通过交付全量数组验收后，训练启动使用清单和文件存在性预检，不重复读取近 TB 的全部图像。如果已准入文件之后发生 I/O 损坏、帧号错配或出现未登记的无效深度，读取会明确报错，**不回退旧 scene、不返回 None、不在各 worker 内随机换样本**。需要补充可审计的预检排除记录后重启；此处不声称任意运行时存储故障都能自动恢复。

## 索引和几何

预切 recon 包的原始起点从严格解析的包名取得，并与样本中已有 `window_start` 核对：

```text
scene_source_start = materialized_package_start + local_window_start
```

在滑窗覆盖 `meta.window_start` **之前**挂接 scene，避免丢失原包偏移。XP 的 join_key 和原始帧号、HOI4D 的 raw_frame_ids 也会与所切运动窗口首帧核对。

磁盘存 `depth_m`，reader 在 CPU 上用 `K_depth` 计算：

```text
Z = depth_m
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

输出 `first_img: uint8[H,W,3]`、`xyzmap: float32[H,W,3]`、`K_depth` 和有效窗口长度内全真的 `has_scene_mask`。保留局部深度空洞的零 XYZ。XYZ 位于所选帧相机坐标系；不除以 1000、不拟合 GT 尺度、不改 `K_fullimg`。原有坐标/手部监督不变。

旧 H5 内的 first_img/xyzmap/K_depth 和旧 external_scene sidecar 在新动态入口不再读取；静态旧实验行为不变。缓存索引在进程内共享，每个 dataset/worker 最多开 2 个 H5；fork/spawn 后不会复用父进程句柄。现有 collate 在 CPU 按模型配置短边 112 缩放：RGB 双线性、XYZ 最近邻，再 padding。当前 touch loss=0，不把 HOI4D 全分辨率 XYZ 原图传到 GPU。模型最终输入仍是 `[B,1,6,H,W]`，通道顺序 XYZ、RGB。

## 新实验与启动

- 有 XP、无 SHOW3D：`conf/experiment/0906_xperience_no_show3d_sliding10_frame_scene.yaml`
- 无 XP、其余数据配比不变：`conf/experiment/0906_no_xp_sliding10_frame_scene.yaml`

对应 `train_sh/` 内同名 `.sh`。脚本从头训练，沿用旧启动器的八卡/有效全局 batch=64 合约；不会自动恢复旧 checkpoint。只完成代码修改和测试，没有替用户启动训练。

可通过 `XP_FRAME_SCENE_ROOT`、`HOI4D_FRAME_SCENE_ROOT`、`DA3_FRAME_SCENE_ROOT` 改变缓存挂载位置。

只做启动配置预检、不启动训练：

```bash
PREFLIGHT_ONLY=1 bash train_sh/0906_xperience_no_show3d_sliding10_frame_scene.sh
PREFLIGHT_ONLY=1 bash train_sh/0906_no_xp_sliding10_frame_scene.sh
```

完整候选窗口索引检查 + 真实 getitem/collate + 两个 CPU worker 读取测试（非模型 forward、非全量数组重验）：

```bash
/root/miniconda3/envs/genmo/bin/python -B -m script.check_sliding_scene_delivery \
  --output /inspire/hdd/global_user/ky26130/dataset_indices/sliding_scene_preflight_20260906.json
```

回归：`python -B -m unittest script.sliding_scene_unittest`，另配合原有 sliding-window、scene-mask、package-exclusion、XP 配置和 provenance 测试。

缓存 H5、冻结交付协议/验收报告、原始训练 H5、旧实验文件和已运行任务均未改动。回退到旧实验即恢复旧 scene 读取方式；不需要恢复/重建任何原始数据。
