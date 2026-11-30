# ARCTIC infill evaluation

ARCTIC 复用已有的 reference/sidecar-missing 协议：把 37 条 test 序列切成不重叠、最长
120 帧的窗口，默认保留全部具有待补帧且每只目标手至少有一个视觉锚点的窗口。当前 staging
数据对应 166 个窗口。

Ours 与当前 HOT3D fair evaluator 的 regression 分支保持一致：每个窗口只调用一次
`forward_regression_test`，直接取 regression 对缺失帧的结果。它不运行 DDIM，也不做左右
双向融合。对于 `cam0_prev_go_abs_transl`，只进行表示本身必需的单次预测方向 delta 展开。

一条命令完成窗口构建、多卡分片和四类方法的比较：

```bash
bash script/run_arctic_allgap_infill_comparison.sh \
  --ckpt /path/to/checkpoint.ckpt \
  --gpus auto
```

默认包含：

- Ours one-pass regression；
- 相同可见锚点上的 MANO 参数 interpolation；
- HaWoR 自己的 RGB regressor + 发布版 120-frame infiller；
- Dyn-HaMR Stage-I HMP 与 full refinement。

HaWoR 和 Dyn-HaMR 都使用同一份 frozen ARCTIC target/observation mask。HaWoR 从相同的
可见 YOLO 框重新跑自己的 RGB regressor；Dyn-HaMR 解码相同 sidecar 中已经缓存的 HaMeR
token。两者都看不到 target slot 的框、crop token 或 MANO GT。

`--gpus auto`、`--min-free-gpu-gib`、`--max-gpus` 和 `CUDA_VISIBLE_DEVICES` 的语义与
HOT3D 入口一致。也支持 `--run-dir` 自动选择最新 checkpoint，以及 `--seq`、
`--max-windows-per-seq`、`--selection`、`--force` 和 `--dry-run`。用
`--methods regression,interpolation` 可以只跑 Ours 与插值。端到端快速检查可用：

```bash
bash script/run_arctic_allgap_infill_comparison.sh \
  --ckpt /path/to/checkpoint.ckpt \
  --gpus 0 \
  --smoke
```

`--smoke` 只限制外部 baseline 为一个窗口，并降低 HMP/full 的可调外层迭代；这种结果不会
写入正式统一比较表。正式结果默认写入：

```text
outputs/arctic_regression_infill/<package>/<checkpoint>/regression/
reports/arctic_regression_infill/<package>/<checkpoint>/regression/
```

主指标在固定第一相机坐标系 C0 中计算，并保留失败预测在 coverage 分母。统一报告按两种
聚合口径同时输出：

- `frame-weighted`：每个有效 target hand-frame 等权；逐 gap 的 W/WA 再按该 gap 的有效
  target hand-frame 数加权；
- `equal-gap macro`：每个指标先在每个连续 gap 内独立计算，然后每个可评 gap 权重为 1。

Gap-W 在每个 gap 的前两个有效 target 帧上拟合 Sim(3)，因此单帧 gap 不参与 W；Gap-WA
在该 gap 的全部有效 target 帧上拟合 Sim(3)。每种聚合口径均分别报告以下两个支持集：

- `all_targets`：Ours regression、interpolation、HaWoR，覆盖 two-sided 和 one-sided；
- `two_sided`：上述方法与 Dyn-HaMR 在完全一致的 inbetweening 支持集上比较。

Dyn-HaMR 不支持 one-sided extrapolation，因此不会把筛过的 two-sided 结果冒充全量结果。
正式统一报告为
`arctic_allgap_infill_comparison.json` 和 `arctic_allgap_infill_comparison.md`。

## Qualitative visualization

下面的入口读取正式报告引用的缓存，不重新运行任何模型。视频以同一个 C0 坐标显示 RGB、
GT、Ours regression、interpolation、HaWoR、Dyn SLERP/HMP/full，并在 XY/XZ 两个视角
叠加 GT 与预测骨架：

视频逐帧标出目标手的视觉条件：蓝色为 detector/crop 输入存在的 observed anchor，红色为
真正出画的 target，紫色为仍在画内但 detector 漏检的 target；黄色竖线是当前帧。只有蓝色
帧向模型提供视觉条件，红色和紫色帧都是待 infill 帧。

```bash
bash script/run_arctic_allgap_visualization.sh \
  --gap seq_11_w0004_s000480_e000600:4 \
  --gap seq_6_w0003_s000360_e000480:1 \
  --gap seq_13_w0001_s000120_e000240:1
```

不传 `--gap` 时，脚本扫描 8–60 帧的 two-sided gap，要求所有方法完整覆盖，生成
`candidate_ranking.{json,md}`，再自动渲染不同原始序列的前三名。只生成候选排名可用：

```bash
bash script/run_arctic_allgap_visualization.sh --rank-only
```

`--gap` 的格式为 `CASE_ID:SEGMENT_INDEX`。默认输出到正式报告目录下的
`visualizations/allgap_methods/`；可用 `--context`、`--frame-stride`、`--fps` 和
`--output-dir` 调整。

### World-space MANO visualizations

只比较 GT 与 Ours、逐帧查看真实 MANO mesh 时：

```bash
bash script/run_arctic_infill_world_mesh.sh \
  --gap seq_13_w0001_s000120_e000240:1
```

生成类似 HaWoR Fig. 3 的静态轨迹方法对比图时：

```bash
# gap 及其上下文
bash script/run_arctic_infill_trajectory_figure.sh \
  --gap seq_13_w0001_s000120_e000240:1 \
  --scope gap

# 完整 120-frame window
bash script/run_arctic_infill_trajectory_figure.sh \
  --gap seq_13_w0001_s000120_e000240:1 \
  --scope window \
  --poses 14 \
  --figure-width 28 \
  --figure-height 16 \
  --suffix large
```

静态图对所有方法使用同一个自动选择的 world-space 观察方向、坐标范围和缩放，并把多个
采样时刻的 mesh 沿轨迹铺在各自面板；GT 不叠加到方法面板。每个方法同时标出 C0、wrist
和 root-relative gap MPJPE，避免手型正确但绝对 world 位置错误的方法在视觉上占优。可用
`--elev`、`--azim` 手动旋转观察方向。GT、Ours、interpolation、
Dyn SLERP/HMP 使用缓存中的原生 MANO 参数；HaWoR 与 Dyn-HaMR full 的正式缓存只保留
MANO21 joints，因此图中明确标成仅用于可视化的 joints-to-MANO fit。定量分数仍始终使用
原始缓存 joints，不使用拟合后的 mesh。

### Complete source sequence

普通评测 manifest 会故意略过没有 target gap 的窗口。若要画真实原始序列的完整轨迹，可用：

```bash
bash script/run_arctic_full_sequence_trajectory.sh \
  --ckpt /path/to/checkpoint.ckpt \
  --seq 13 \
  --side right \
  --gpus auto \
  --poses 24
```

`seq_13` 会覆盖原始 700 帧和全部 6 个非重叠窗口，而不是只画某个 120 帧窗口，也不会漏掉
原协议中因“没有 gap”而跳过的 `240:360`、`480:600`。脚本把每个窗口自己的 C0 结果先
变换回同一个 ARCTIC world 再拼接；所有方法使用相同的原始采样帧、视角、世界坐标范围与
缩放。Ours 和 HaWoR 会补跑完整 6 个窗口；Dyn-HaMR 复用已有 gap 缓存，在无 gap 窗口中
保持 frozen HaMeR 可见帧 frontend（没有需要 HMP 修改的 target）。准备完成后可加
`--render-only` 只重新画图，不再运行模型。
