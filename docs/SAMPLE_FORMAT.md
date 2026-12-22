# GenHand sample 对接说明

适用于 HOT3D、TACO、HOI4D、ARCTIC 等已有数据。一个 sample 是一段序列，加载后为 Python 字典；下面是合 batch 前的常见字段。`T` 为帧数，双手维度 `2` 的顺序是左手、右手。字段是否可用取决于数据源和加载配置。

| 内容 | 字段与形状 | 说明 |
|---|---|---|
| 双手 MANO | `mano_params_c`、`mano_params_w` | 分别为相机系、原始世界系，内部结构见下表 |
| 2D 关键点 | `kp2d [T,2,21,2]` | 原图像素坐标 |
| 手框 | `bbx_xys [T,2,3]` | 中心 x、中心 y、正方形边长，单位像素 |
| 图像 | `first_img [H,W,3]`、`image_paths` | 场景参考帧 RGB（uint8）及逐帧图像路径 |
| 图像特征 | `f_imgseq [T,2,1024]` | 逐帧双手图像特征 |
| 场景几何 | `xyzmap [Hd,Wd,3]` | 场景参考帧的逐像素 XYZ；分辨率可与 RGB 不同 |
| 相机内参 | `K_fullimg [3,3]`、可选 `K_depth [3,3]` | 分别对应原图和场景几何图 |
| 相机外参 | `T_w2c [T,4,4]`、`T_w2c_raw [T,4,4]` | 前者相对源序列首帧归一化；后者为原始世界→相机变换 |
| 相机运动 | `cam_angvel [T,6]`、`cam_tvel [T,3]` | 帧间旋转增量（6D 表示）和平移增量，并非每秒速度 |
| 重力信息 | `R_c2gv [T,3,3]`、`gravity_vec [3]` | 相机到重力对齐坐标系的旋转、世界系重力方向 |
| 文本 | `caption`、`text_embed [77,1024]`、`has_text` | 当前选中的描述、文本特征及有效标记 |
| 有效性 | `mask` | 手、图像特征、框等的有效标记 |
| 基本信息 | `length`、`meta`、`join_key`、`source_file` | 帧数、数据来源与序列信息、关联键、样本文件路径 |
| 可选标注 | `joints_3d_c/w [T,2,21,3]`、`joint_confidence [T,2,21]` | 部分数据直接提供的 3D 关节及置信度 |

`mano_params_c` 和 `mano_params_w` 都包含：

| 子字段 | 形状 | 含义 |
|---|---|---|
| `pose` | `[T,2,45]` | 15 个手指关节的轴角，单位弧度 |
| `shape` | `[T,2,10]` | MANO 手型参数，按帧存储 |
| `global_orient` | `[T,2,3]` | 手根旋转，轴角、弧度 |
| `transl` | `[T,2,3]` | 平移，单位米 |

对接时注意：

- 文件通常为 HDF5。文本可存为多条 `text_options / text_embeds`，加载器选出 `caption / text_embed`；图像特征、场景也可能从外部配套文件补入。
- 有效性看 `mask`：`hand_valid_mask [T,2]`、`has_bbx_mask [T,2]`、`has_f_imgseq_mask [T,2]`；有逐关节标注时还可能有 `joint_valid_mask [T,2,21]`。填零不代表有效标注。
- 将 `mano_params_w` 投影到原图时，使用 `T_w2c_raw` 和 `K_fullimg`。图像缩放后要同步缩放内参。

读取入口：[HandDataset](../dataset/runtime/hand_dataset.py)；HDF5 字段读取：[h5_io.py](../dataset/runtime/h5_io.py)。
