# Sliding10 文本坐标修正：实施计划

日期：2026-09-14。状态：**几何 sidecar 与窗口重写文本/T5 sidecar 均已全量构建，loader 接入和验收完成；尚未启动正式训练。**

## 1. 要解决什么，以及不改什么

当前训练把长序列切成 120 帧窗口，stride=10，并已按窗口起点读取 RGB/scene。但原先带坐标的文本与缓存文本 embedding，可能仍描述原序列首帧里的物体位置。因此窗口从第 10、20……帧开始时，图像和坐标条件可能不对应。

目标：让每个训练窗口使用**它自己的首帧、它自己的输入图像坐标系、文本所指物体**的坐标；不能可靠恢复时明确关闭该坐标条件。

本方案采用独立的几何与文本/T5 sidecar，不重打包完整数据集。保持：

- 原始 H5、RGB、深度、MANO 数据、现有 scene sidecar 不变。
- 当前 120 帧窗口、stride=10、短序列与末尾窗口规则不变，不改 FPS。
- train/val/test 划分、数据源配比、已批准的数据排除规则不变。
- 不给 HoloAssist、Xperience、EgoDex 凭空增加原先没有的物体坐标条件。
- reconstruction 的 `force_no_text=true` 继续生效，不通过 sidecar 偷偷加入坐标条件。
- 不顺带修改 LatentAct、generation metrics、wrist/contact 条件协议、loss 权重或随机噪声方案。
- 新实验继承 0913 joint-infill recipe，并单独打开 source-mode 路由：generation/text source 只贡献 diffusion loss，reconstruction/infill source 仍贡献 regression + diffusion；旧实验默认关闭。
- 不修改当前运行中的实验，不覆盖旧 checkpoint，不自动启动正式训练。

这里的“coordinate”是文本中的物体二维位置，不等于手腕位置，也不自动等于接触点。

## 0. 本次执行结果（2026-09-14）

已完成 pilot、两层全量 sidecar、loader 接入和自动验收。正式训练仍保持 opt-in，未启动，也未改写原始 H5、旧 checkpoint 或旧实验输出。

两层产物根目录：

```text
几何：/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1/
文本：/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1/
```

可复现的验收入口：

```bash
PY=/root/miniconda3/envs/genmo/bin/python
cd /inspire/hdd/global_user/ky26130/gen_hand
"$PY" -m script.prepare_sliding_coords validate \
  --root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1
"$PY" -m script.check_sliding_coords \
  --baseline-config /inspire/hdd/global_user/ky26130/outputs/runs/0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/resolved_config.yaml \
  --root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1 \
  --text-root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1
"$PY" -m script.prepare_sliding_coord_text \
  --output-root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1 \
  validate
```

本次全量结果（仅包含目前能从训练 H5 和已核查来源构建的五个 source）：

- 6,713 个 package、1,313,101 个源帧；6,533 个 package 写出 sidecar，压缩 payload 约 20.3 MB，包含报告/目录开销的最终 `du -sh` 约 243 MB。
- 状态：`dynamic_verified` 1,883（OakInk2Clip 1,047、TACO 836）；`partial_dynamic_legacy` 368；`static_first_frame_only` 4,282；`missing_export` 6；`no_coordinate_annotation` 173；`read_error` 1。
- sidecar 内坐标行有效率为 665,107 / 1,641,459 = 40.52%。这个比例不能当作“动作窗口覆盖率”：HOI4D、ARCTIC、HOT3D 的保守 fallback 只在窗口起点为 0 时有效，非零滑窗会显式关闭坐标条件。
- `reports/validation.json`：6,533 个 sidecar 全部通过形状、dtype、有限值、范围、帧号单调性检查（`errors=0`）。
- 第二层文本 sidecar 覆盖同一清单中的 6,713 个 package：6,494 个写出 `.meta.npz + .embeddings.npy`，180 个缺几何 sidecar，39 个几何 sidecar 明确为 0 个可信 slot。
- 共枚举 60,093 个合法 120/10 窗口；写出 36,496 条有效 `float32 [77,1024]` T5 embedding。52,550 个无效“窗口 × 带坐标文本选项”不写 embedding，运行时回退到同组 `without_coord` 文本。
- 文本 sidecar 实际 embedding 文件合计 11,511,377,664 bytes，metadata 21,590,436 bytes，目录最终 `du -sh` 约 12 GB。`reports/validation.json` 检查 6,494 个包，`errors=0`。
- 文本 `reports/loader_preflight.json`：OakInk2Clip/TACO/HOI4D/ARCTIC/HOT3D 各抽 24 个真实窗口，共 120 个样本、5/5 source 通过。覆盖 `aligned_with_coord`、`selected_without_coord` 与 `fallback_without_coord` 三条路径；文本坐标与 token 坐标只存在四位小数舍入误差。
- 真实 batch smoke 同时放入上述三种状态，collate 后 `text_embed=(3,77,1024)`、`coord_ratio=(3,2,2)`、`coord_mask=(3,2)`，有效 slot 数为 `[1,0,0]`，embedding 全部有限。
- pilot 已为每个 source 生成轻量首帧叠点预览；全量预览最多 80 张写入 `previews/`，没有做正式 MANO/3D 渲染。

实现入口为 `script/prepare_sliding_coords.py`、`script/prepare_sliding_coord_text.py`、`dataset/hand_dataset.py`、`dataset/batching.py`、`script/train_minimal.py`、`model/gen_hand.py` 和 `conf/experiment/0914_sliding10_text_sidecar.yaml`。新实验直接继承 `0913_xperience_holoassist_delta_go_joint_infill`，使用 `aligned_coord_text + coord_token_mode=append_text`，并打开 `generation_sources_diffusion_only=true`。当基线选中带坐标文本且窗口行有效时，按窗口首帧重写数字并加载由该精确字符串重新编码的 T5 embedding，coordinate token 使用同一行、同一 slot；基线选中 `without_coord` 时两路都关闭；窗口坐标无效时回退到同组 `without_coord` 文本和原 H5 embedding。reconstruction source 仍由 `force_no_text=true` 屏蔽两类 sidecar，并保留 0913 的 joint-infill regression + diffusion 目标。

当前仍是安全降级而非“所有来源都已修复”：EgoDex、Xperience、HoloAssist 没有被凭空补坐标；HOI4D/ARCTIC/HOT3D 的非零窗口原始逐帧物体定义尚未确认，OakInk2Clip 的 6 个缺导出包也未跨 split 猜测复用。若要把这些来源升级为动态坐标，需另行定位并验证原始 mask/轨迹/图像身份后再生成新的 sidecar 版本。

## 2. 已核查的基础与尚未确认的部分

基线配置：

```text
/inspire/hdd/global_user/ky26130/outputs/runs/
0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/
resolved_config.yaml
```

上述换行仅为展示；实际使用完整的单一路径。执行时保存配置哈希、代码版本与工作区差异清单，避免后续不知道修复对应哪一版训练。

| 数据源 | 当前相关包数量 | 找到的候选坐标来源 | v1 处理原则 |
| --- | ---: | --- | --- |
| OakInk2Clip | 1,518 | object_export 中 train 同名匹配 1,512；含逐帧物体位姿、相机和 mesh 引用 | 核对真实序列/帧身份后重建原定义的投影点 |
| TACO | 磁盘 857；已有排除后长度缓存 856 | object_export 中同名文件 857 | 保留排除项，按 target/tool 身份重建原定义投影 |
| HOI4D | 2,957 | object_export 中同名文件 2,957；未找到原始逐帧分割 mask | 原标注来自 mask，不能直接把 3D 中心称为等价修复；见第 5 节 |
| ARCTIC | 270 | 270 个包可定位相应原始 object 文件；原始 split/2D 标注目录可访问 | 优先恢复原有 2D object-keypoint 定义；尚需逐帧映射验证 |
| HOT3D legacy | 1,112 | processed 数据、旧 annotation cache 可访问，但 cache 指向的旧 objects.json 路径当前不可用 | 非零起点不沿用旧坐标；继续定位物体轨迹来源 |
| EgoDex / Xperience / HoloAssist | 本次不扩充坐标标注 | 当前所查训练文本路径使用无坐标描述 | 保持原策略，做防误接入检查 |

说明：

- “同名文件存在”不是“坐标已验证可用”。Oak/TACO/HOI 目前各抽查 30 个包的长度、原始帧号和相机外参一致；尚不是全量逐帧验收。
- Oak 缺少同 split 导出的包包括 `1997, 2426, 3060, 3089, 5093, 898`。`898` 在 export/test 中有同名文件，但**不能仅凭编号跨 split 使用**；必须先证实物理序列、相机和帧身份完全一致。
- ARCTIC 的原始 object 文件存在，不代表所有所需 2D 标注和图像变换已经验证。
- HOT3D 的结论是“目前没有定位到可用轨迹”，不是断言整个存储里绝对没有。
- 当前有效训练包/窗口数量最终以 loader 的过滤后清单为准，不能直接使用磁盘文件数。

候选只读来源：

```text
/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/object_export/
  sequences/{oakink2clip,taco,hoi4d}/{train,test}/seq_*.npz
  meshes/{dataset}/manifest.json

/inspire/dataset/arctic/v1/data/arctic_data/data/
  raw_seqs/
  splits/
  meta/

/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed/
```

## 3. 存储方案：几何与文本/T5 两层 sidecar

建议新目录：

```text
/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1/
  manifest.json
  sources/<source_uid>/<split>/<package_uid>.npz
  reports/inventory.json
  reports/coverage.json
  reports/missing_or_invalid.jsonl
  reports/validation.json
  reports/loader_preflight.json
  previews/
```

`source_uid` 区分数据源、版本和实际数据根；`package_uid` 绑定物理序列/相机/原始帧号，不使用裸 `seq_123` 作为跨数据源全局键。

### 3.1 每个包存什么

| 字段 | 类型/形状 | 用途 |
| --- | --- | --- |
| `source_frame_ids` | int64 `[T]` | 与动作、窗口首帧图像进行显式对齐 |
| `coord_ratio` | float32 `[T,N,2]` | 原图规范下的归一化二维坐标 |
| `coord_valid` | bool `[T,N]` | 当前帧该点是否可用；无效点填零但不能被读取为有效 |
| `instance_ids` | 固定字符串 `[N]` | 稳定的真实物体身份，不按每帧左右顺序重新编号 |
| `coordinate_kind` | 固定字符串或编码 `[N]` | 如 bbox_center、object_origin、keypoint_mean、mask_anchor |
| `prompt_binding` | 元数据 | caption group/角色/物体实例/coordinate slot 的对应关系 |
| `image_convention` | 元数据 | 宽高、旋转、裁剪、缩放以及归一化公式 |
| `provenance` | 元数据 | 原文件、source/split、相机、生成器版本、源文件指纹 |

几何层不写 RGB、depth、完整 mesh、T5 embedding 或重复 MANO 数据。读取 NPZ 使用非 pickle 格式；大段诊断放报告，不逐帧重复字符串。

可以存每一帧的坐标，但**一个窗口只读取窗口首帧那一行**，不把未来物体轨迹送给模型。源标注有缺帧时保持缺失，不跨缺口插值来伪装完整覆盖。

### 3.2 文本层与实际空间

文本层每个包存一个小型 `.meta.npz`，其中包含合法窗口起点、带坐标 option 到原 H5 同组 `without_coord` option 的映射、caption-coordinate slot mask、稀疏 embedding row lookup 和重写后的精确文本；有效记录存入可 mmap 的 `.embeddings.npy [R,77,1024] float32`。无效窗口不分配全零 embedding 行。

几何层最终约 243 MB；严格保持旧输入表示需要为每个不同数字字符串重新编码 T5，因此文本层最终约 12 GB，而不是原先只使用 coordinate token 时估算的 1 GB 内。2026-09-14 构建前复查有约 553 GB 可用空间，构建后仍有充足余量。没有复制 object_export、RGB 或 MANO，也没有删除任何旧数据。

## 4. 文本怎么办：不能只改字符串，留下旧 embedding

当前代码既有文本 embedding，也有 `coord_ratio / coord_mask / has_coord` 独立坐标通路。必须一起处理，不能只让图上的点变了、T5 中的旧数字还留着。

### 最终采用的新实验输入

用户要求与 0910 的输入表示严格一致，因此最终采用**窗口重写的数字文本 + 由该精确文本重新编码的 T5 embedding + 同一窗口行的独立 coordinate token**，而不是只保留无数字文本。

例如：

```text
原序列首帧文本：拿起位于 <0.2500,0.6000> 的杯子
新窗口数字文本：拿起位于 <0.4300,0.5800> 的杯子
新窗口 T5：重新编码上面这条精确字符串
新窗口 coordinate token：同一窗口首帧原始浮点值 (0.43, 0.58)
```

具体操作：

1. 仍先按 0910 的 `consistent_text_per_source`、caption group 与 `text_stripped_prob=0.5` 选择 option；sidecar 存在不等于强制启用坐标。
2. 若选中 `with_coord` 且窗口几何有效，把文本中每个旧坐标 occurrence 映射到稳定 object slot，用四位小数重写，再读取这条文本自己的新 T5 embedding。
3. coordinate token 读取同一窗口起点和相同 option slot；它保留原始 float32 精度，文本仅有约 `5e-5` 的显示舍入误差。
4. 若选中 `without_coord`，保留原 H5 文本与原 embedding，并关闭 coordinate token。
5. 若选中 `with_coord` 但该窗口几何无效，回退到同 caption group 的 `without_coord` 文本与原 embedding，同时关闭 token；没有可靠 fallback 时关闭文本，而不继续使用旧坐标。
6. 多物体不按横坐标重排，不把别的备选 caption 的 slot 混进当前 option。身份不明确的行不生成 embedding。

这仍是一个新实验，因为窗口非零起点的条件内容发生了修正；但通路类型与 0910 相同，不再把“无数字语义文本 + token”当作正式方案。

## 5. 各数据源怎样恢复，哪些不能假装“已经修好”

### 5.1 共用检查

按真实序列 + 相机 + 原始帧号匹配训练包和源标注，再计算坐标。窗口起点要继承现有 scene loader 的索引规则：

```text
源序列位置 = 预切包在源序列中的起点 + 包内滑窗起点
```

但不能把“原始视频帧号”直接当数组下标。涉及重采样/非连续帧时，通过 `source_frame_ids` 显式查行；若 H5 和 export 已逐行严格对齐，使用相同包内行号并再次核对帧身份。

通用 3D 点投影：

```text
p_camera = R_object_to_camera @ p_object + t_object_to_camera
(u, v)   = project(K, distortion_if_needed, p_camera)
xy       = map_to_actual_window_first_image(u, v)
ratio    = (xy.x / image_width, xy.y / image_height)
```

实际归一化以原标注定义为准，明确检查 `W/H` 与 `W-1/H-1` 差别；图像 resize/crop/旋转只能应用一次。坐标必须与送进模型的首帧 RGB 对应，batch padding 不改变点的原图含义。

有效性至少包括：源标注有效、帧匹配、物体身份匹配、投影有限且深度为正、点位于实际图像范围。不能用 clamp 把越界点变成有效点。投影可用不等于物体实际可见；能获得可见性信息时单独记录，未知时不声称通过遮挡检查。

### 5.2 OakInk2Clip

- 参考 `dataset/oakink2clip.py` 中旧标注生成逻辑。
- 原点通常为 canonical mesh 的包围盒中心，经 `T_object_to_camera` 投影；不能无条件改成平均顶点或物体原点。
- mesh 通过 export 的 manifest 解析，不猜测文件名。
- 用程序元数据/实例 ID 将文本里的对象与 export 实例绑定；同类多个物体不依赖类别名猜测。
- 检查旧代码遇到 mesh 缺失时的 fallback，先做第零帧对照。如果旧标注本身异常，单独记录，不调投影去硬拟合异常旧值。
- 缺失导出/歧义实例默认关闭该坐标，保留动作样本。

### 5.3 TACO

- 参考 `dataset/taco.py`；旧实现实际投影物体变换的平移，也就是 canonical origin，不以注释里的“center”为唯一依据。
- 分清 target 和 tool，遵守同一条 prompt 的角色绑定。
- 保留 `seq_7046` 等已有排除，不能因为有导出文件就重新纳入训练。
- 核对单位、相机外参方向和首帧旧值后逐帧重建。

### 5.4 ARCTIC

- 优先读取原标注中的 `2d/kp3d`，按原 builder 的 object-keypoint 均值定义恢复，不先另造 mesh-center 标签。
- 由 H5 的 subject、sequence、view、image path 和 source frame 信息定位标注。
- 核对原始帧号与 `ioi_offset` 的关系，不能直接把包内下标当视频帧。
- 原实现对 ego 图像存在 `0.3` 缩放；必须结合当前缓存图像尺寸验证是否已做，避免重复缩放。
- 若 2D 标注匹配失败，单独报告；仅找到 `.object.npy` 不足以宣告该包已修复。

### 5.5 HOI4D

旧二维点来自分割 mask：排除特定背景值后，取靠近前景质心的前景像素。它不是固定的物体原点，也不必等于 3D 包围盒中心。

v1 默认做法：

1. 尝试定位对应原始逐帧 mask，找到后沿用原算法。
2. 找不到 mask 时，仅在能确认当前输入图像就是原标注所对应图像的窗口，保留原二维点。通常是原包首帧，但必须验证图像/原始帧身份，不能只检查 `window_start == 0`。
3. 其他窗口使用无坐标文本，明确记录 `missing_original_mask`；这叫安全降级，不叫全量恢复。

可选后续方案：用旧 mask 点与 mesh 求表面锚点，再随对应刚体/关节部件投影，或定义新的几何中心标签。这两者都改变了原标注语义，必须用独立 `coordinate_kind` 和实验配置，先人工验证，再决定是否全量启用；**不在 v1 默认偷偷替换**。Laptop 等分部件物体也不能直接当成两个独立文本目标。

### 5.6 HOT3D legacy

- 检查 annotation cache 指向的 objects.json 是否存在可验证的新路径；不全盘无边界扫描、不复制视频。
- 若找到真实逐帧物体轨迹，再结合当前图像旋转/去畸变约定实现投影。
- 找不到时，与 HOI4D 一样，仅保留已确认原图身份一致的旧首帧坐标；其他窗口关闭坐标条件。
- 不用 GT wrist 或未来手部轨迹替代物体位置。HOT3D raw reconstruction 也不因此增加文本条件。

## 6. 代码接入位置与约束

计划新增：

- `dataset/hand_dataset.py` 中的 `SlidingCoordinateStore` / `SlidingCoordinateTextStore`：两层 sidecar reader、帧身份检查、prompt 绑定、fallback 与进程内有界缓存。
- `script/prepare_sliding_coords.py`：audit / build / validate / visualize 子命令。
- `script/prepare_sliding_coord_text.py`：audit / build / validate 子命令及 T5 离线编码。
- `script/check_sliding_coords.py`：真实 loader/collate 的预检。
- `script/sliding_coords_unittest.py`：单元与回归测试。
- 一个继承 0913 joint-infill 实验的新配置及对应启动入口；旧配置默认关闭 sidecar 和 source-mode 路由。

计划最小改动：

| 位置 | 要处理的问题 |
| --- | --- |
| `script/train_minimal.py`、配置 schema | 新的可选 sidecar root / policy 向数据源传递；旧实验默认 off |
| `dataset/hand_dataset.py` 文本选择 | 保留 0910 option/group 选择；有效行换成重写文本和匹配 T5，无效行使用同组无坐标 embedding |
| `SlidingWindowHandDataset` | 窗口和 scene 起点确定后，按相同帧身份挂接坐标；保存预切包偏移，防止被新 meta 覆盖 |
| collate / 坐标字段整合 | 多物体 padding 与 mask 一致；明确区分无标签和有效零值 |
| `model/gen_hand.py`、必要的推理入口 | 显式字段优先；按 `is_reconstruction_source` 路由训练模式，text generation 只计 diffusion loss，reconstruction/infill 保留两种 loss |
| `model/hand_pipeline.py` | 检查辅助 touch 路径不会读取被禁用的旧坐标；不改变现有 loss 权重 |

当前 `_ensure_coordinate_fields` 可能从多个 text_options 汇总坐标，文本选择又发生在外层滑窗之前，因此接入不能只是“在字典里多写一个字段”。需要对最终送入模型的字段做端到端断言。

训练中的坐标标签有效性与条件 dropout 分开表达：缺失/错误坐标必须在所有消费路径不可用；随机条件 dropout 是否影响原有监督遵守基线策略，不顺便重定义 loss。基线 touch 权重为 0，也仍需测试以免以后开启时出现泄漏。

配置已定稿为独立的 geometry/text roots、`coordinate_text_mode=aligned_coord_text` 和 `missing_policy=disable_coord`。已登记的缺失允许安全降级；宣称有效的文件若损坏、帧号错配或来源哈希变化，直接报错，不回退旧坐标、不在 worker 内随机换样本。

## 7. 按什么顺序执行

### 阶段 A：冻结清单与只读审计

1. 读取基线 resolved config，保存各数据源根目录、排除文件、有效包/窗口清单及版本指纹。
2. 检查新增目录不覆盖既有产物，复查空间和 quota；记录现有用户代码改动，不 reset、不覆盖无关修改。
3. 全量核对相关源的序列身份、帧号、长度、相机、mesh 引用、文本组/实例绑定和无坐标 embedding 可用性。
4. 报告按“缺文件 / 身份不符 / 缺帧 / 缺 mesh / 绑定歧义 / 缺文本缓存”等原因分开统计。

交付：`inventory.json` 和可定位具体包的缺失报告。不能只输出一个覆盖百分比。

### 阶段 B：小样本 pilot

1. 每个相关来源选 5–10 个包，包含移动物体、多物体、短序列、尾窗和已知缺失例子。
2. 取首窗、起点 10、中间窗口和实际尾窗。使用现有窗口枚举器，不假定尾窗一定是 10 的倍数。
3. 只生成这些包的 sidecar 与轻量 RGB 叠点图；不做 MANO/3D 正式渲染。
4. 同定义可重建的来源检查源首帧与旧标注的一致性；拟定以当前图像下约 2 像素为初始诊断阈值，同时记录归一化误差及文本小数舍入误差。阈值需适配真实分辨率，不能当成所有来源共同的绝对正确证明。
5. 从实际字节量/耗时外推全量成本。pilot 有系统性偏移时先修投影/映射，不能直接全量生成。

交付：小样本坐标、对照预览、误差报告与实际存储估算。

### 阶段 C：全量 sidecar 生成

1. 先生成已通过 pilot 的来源；HOI4D/HOT3D 按显式 fallback 策略处理，不伪造非零窗口坐标。
2. 几何层低并发 CPU 构建；文本层使用本地冻结 T5-3B 在一张明确指定的空闲 GPU 上批量编码，仍按 source 串行扫盘，避免大规模并发 I/O。
3. 采用逐包原子写入，重跑同一 output root 是幂等的；当前 CLI 尚未提供带源指纹校验的 `--resume` 参数，因此不把中断后的目录直接当作完成版本，只有重新写出并校验 manifest 后才发布完成状态。
4. manifest 绑定生成配置、数据源身份及产物校验信息，未完成/过期版本不能被训练当作完整版本加载。
5. 报告包、帧、实际窗口三级覆盖率；额外报告被 sampler 加权后的坐标可用性，避免小数据源的高覆盖掩盖主数据源缺失。

交付：不可变 sidecar 版本、`coverage.json`、完整缺失原因表。

### 阶段 D：接 loader，保持默认关闭

1. 完成第 6 节的 reader、字段传递及文本去旧坐标接入。
2. 保持 scene 既有过滤，coordinate 缺失默认只禁用该条件、不删除动作样本，因此数据划分与动作样本池不因本功能暗中变化。
3. 保持无坐标来源及 reconstruction 行为不变；不把 train sidecar 挂给 val/test。
4. 新配置明确记录输入表示调整。旧配置关闭功能时，数据字段和采样行为应通过回归测试。
5. 将坐标选择逻辑做成可复用入口，推理启用坐标时也必须声明坐标来自首帧用户输入还是标注；不默认给现有 HoloAssist 评测加条件。

交付：代码改动、新配置、变更说明；不改现有正在跑的实验。

### 阶段 E：验证与验收

自动检查：

- 所有已发布有效行满足形状、dtype、有限值、有效 mask、帧身份与范围约束。
- 构造运动物体测试，确保窗口 0 和窗口 10 真正取不同帧，而不是只改 meta。
- 预切包偏移、非连续 raw frame IDs、短序列、尾窗、多物体、缺失物体全部有测试。
- 文本对象绑定不串位；选了哪个 caption group，就使用哪个对象集合。
- 更新坐标时不残留旧数字文本 embedding；缺失坐标不被 caption fallback 或 touch 分支重新激活。
- `force_no_text`、已有坐标启用策略、CFG/dropout 的行为符合显式配置。
- 真实 getitem/collate、两个 CPU workers、缓存边界与进程隔离测试通过。
- 旧 sliding-window、sliding-scene、scene-mask、package-exclusion、reconstruction-policy 相关回归通过。

人工检查：

- 合计约 60–100 个窗口首帧的轻量叠点图，覆盖每个来源及多物体/移动物体/尾窗。
- 图上显示 source、原始帧号、窗口起点、prompt、物体 ID、coordinate_kind、是否 fallback。
- HOI4D/HOT3D 的未恢复窗口明确显示“无坐标条件”，不能用一个看似合理的点遮盖缺失。

可选 smoke：有合适 GPU 资源时，加载 checkpoint 做 1–2 个 batch forward，检查维度、mask 和 NaN。该检查不训练、不更新 checkpoint，也不用于宣称指标提升；没有 GPU 不阻塞 CPU 数据交付。

交付：`validation.json`、`loader_preflight.json`、预览索引及一条可复现预检命令。

### 阶段 F：交付后再决定训练

本次已按 A–E 完成几何层和文本/T5 层：构建数据、接入代码、测试和输出报告；**没有自动启动正式训练或全量 generation evaluation**。后续若要训练或跑 generation evaluation，需要单独指定 checkpoint、预算和评测协议。

到时先给出实际覆盖率，特别是 HOI4D/HOT3D 的非零窗口可恢复比例，再决定：

- 是否接受“可靠来源修复 + 未恢复来源关闭坐标”的 v1。
- 是否继续补原始 mask/物体轨迹，或单独定义近似标注实验。
- 新实验从头训练还是从现有 checkpoint 微调，以及用什么预算比较新的输入表示。

如果要做 LatentAct 对比，仍另行固定双方条件协议、相同样本和同一指标版本。来自标注的首帧物体坐标虽不含未来轨迹，仍是标注条件，不能笼统描述为“完全没有 GT 输入”；也不能自动视为与 LatentAct contact point 等价。

## 8. 操作入口（已实现）

以下命令已实际执行过；`prepare_sliding_coords` 当前按 source 顺序串行构建，未启用未实现的 `--workers` 参数。

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand

PY_COORD=/root/miniconda3/envs/genmo/bin/python
COORD_ROOT=/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1
TEXT_ROOT=/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1
COORD_BASELINE=/inspire/hdd/global_user/ky26130/outputs/runs/0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/resolved_config.yaml

# 1. 只读源数据，输出清单和缺失原因。
"$PY_COORD" -m script.prepare_sliding_coords \
  --baseline-config "$COORD_BASELINE" --output-root "$COORD_ROOT" audit

# 2. 先在独立 pilot 目录构建/验证少量包。
"$PY_COORD" -m script.prepare_sliding_coords \
  --baseline-config "$COORD_BASELINE" --output-root "${COORD_ROOT}_pilot" \
  build --pilot-per-source 8

"$PY_COORD" -m script.prepare_sliding_coords validate \
  --root "${COORD_ROOT}_pilot"

"$PY_COORD" -m script.prepare_sliding_coords visualize \
  --root "${COORD_ROOT}_pilot" --max-windows 80

# 3. pilot 通过后才全量。
"$PY_COORD" -m script.prepare_sliding_coords \
  --baseline-config "$COORD_BASELINE" --output-root "$COORD_ROOT" build

"$PY_COORD" -m script.prepare_sliding_coords validate --root "$COORD_ROOT"

# 4. 对合法窗口重写带坐标文本，并用冻结 T5-3B 编码精确字符串。
"$PY_COORD" -m script.prepare_sliding_coord_text \
  --geometry-root "$COORD_ROOT" --output-root "$TEXT_ROOT" audit

CUDA_VISIBLE_DEVICES=6 "$PY_COORD" -m script.prepare_sliding_coord_text \
  --geometry-root "$COORD_ROOT" --output-root "$TEXT_ROOT" \
  --device cuda:0 --batch-size 16 build

"$PY_COORD" -m script.prepare_sliding_coord_text \
  --output-root "$TEXT_ROOT" validate

# 5. 单元测试 + 两层 sidecar 的真实 loader 预检，不启动正式训练。
"$PY_COORD" -m unittest script.sliding_coords_unittest
"$PY_COORD" -m script.check_sliding_coords \
  --baseline-config "$COORD_BASELINE" --root "$COORD_ROOT" \
  --text-root "$TEXT_ROOT" --samples-per-dataset 24
```

完成 sidecar 后，新的 joint-infill 实验统一从下面的入口启动：

```bash
# 只检查最终配置、sidecar 清单和 CPU 单测，不初始化真实数据集或训练。
DRY_RUN=1 bash train_sh/0914_sliding10_text_sidecar.sh

# 跑完整的数据、scene、sidecar loader 预检，但不启动训练。
PREFLIGHT_ONLY=1 bash train_sh/0914_sliding10_text_sidecar.sh

# 8 GPU 从头正式训练；默认 batch size 为每卡 16。
bash train_sh/0914_sliding10_text_sidecar.sh
```

这个入口继承 `0913_xperience_holoassist_delta_go_joint_infill`。打开的
`generation_sources_diffusion_only` 只从 regression batch 排除 8 个
generation/text sources；这 8 个 source 仍完整参与 diffusion。8 个
`force_no_text` reconstruction sources 则继续参与 regression 和 diffusion。
它不是 `0913_xperience_holoassist_diffusion_only` 的全局 diffusion-only
消融实验。脚本拒绝环境中遗留的 checkpoint 变量，默认从头训练。

audit 的报告与 build 的完成标记分离，避免仅有 audit 目录就误判为已完成数据版本。pilot 和全量不能混写为同一个完成版本。

## 9. 最终交付标准与回退

满足以下条件才算这次“修复工程交付完成”：

1. 原数据与旧实验未改写，新产物实际大小已记录，版本可追溯。
2. 每个当前有效窗口都有明确决策：有效新坐标 / 验证过的原图坐标 / 无坐标，并有原因。
3. 对外报告文件覆盖、几何有效覆盖和最终训练坐标启用覆盖，三者不混淆。
4. 新坐标、文本语义、首帧 RGB/scene 与物体身份一致；旧 embedding 不夹带过期坐标。
5. 单元测试、已有回归和真实 loader 预检通过；人工预览没有未解释的系统性错位。
6. 新实验可 opt-in，旧实验默认行为不变；没有把“工程验收”写成“模型效果已变好”。

回退只需关闭新 coordinate 配置或切回旧实验入口；原 H5 和旧缓存不需要恢复。新 sidecar 暂时保留便于追溯，删除它属于另一次明确操作，不作为自动回退步骤。

**最终结果：用约 12 GB 的稀疏窗口 T5 缓存消除滑窗中的过期数字文本，同时让 T5 文本与 coordinate token 指向同一窗口首帧；确实缺失的标注继续显式降级为无坐标，不伪造所有数据集都已无损恢复。**
