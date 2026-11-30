# Full-image PRoPE 与 HOT3D raw PNG 缓存交接

本文既记录 full-image PRoPE 分支的数据语义，也是一份可直接交给另一台机器上
Codex 的执行说明。当前最重要的任务不是重写模型，而是在能够访问 HOT3D v3
VRS 的机器上以尽可能短的 wall-clock 时间补齐针孔 RGB 缓存，并通过完整性检查。

性能目标是“尽快完成全量导出”，不是“尽量少占机器”。在不破坏数据正确性、
不让多个 worker 写同一 shard 的前提下，应根据机器 CPU、内存和存储吞吐主动提高
并发，并用实际 PNG/s 选择 shard 数；不要未经测试就沿用保守的 2 shard。
launcher 会先在 `CACHE_ROOT/legacy_timestamp_index.h5` 构建一次共享
`(recording, timestamp)` 索引，各 shard 直接加载它；不存在或为零字节的 legacy
PNG 不进入索引，统一回退到 VRS。每个 shard 默认限制为一个 OpenCV/BLAS 计算
线程，以避免多进程导出时发生线程过量。需要实验单 worker 多线程时可显式设置
`CACHE_CPU_THREADS`，但必须用端到端 PNG/s 证明它更快。

shard 按 recording 分配，而不是按样本编号取模。同一 recording 的所有重叠窗口
始终由一个 worker 连续处理，因此 VRS provider 可以复用，重叠帧不会被多个
worker 重复解码或竞争写入；不同 recording 再按样本数做贪心负载均衡。

PNG 默认使用 compression level 0。它仍然是 lossless PNG；本机 224×224 样本实测
编码约 474 PNG/s，而 level 3 约 141 PNG/s。平均文件约从 97 KiB 增到 148 KiB，
按剩余帧估计增加约 8 GiB，换取显著更短的导出时间。已有 level 3 PNG 无需重写，
不同压缩级别解码后的像素语义相同。

## 给远端 Codex 的任务

1. 阅读本文和“相关实现”中列出的文件，不要重新设计或替换现有 PRoPE 分支。
2. 找到当前机器上 HOT3D v3 `recording.vrs` 的真实根目录。
3. 用一个没有 legacy PNG 的样本验证 VRS 到针孔 PNG 的解码链路。
4. 在确认没有其他机器写同一批 shard 后，用 16/32/64 shard 做短时吞吐比较；
   128 核机器还可以短测 96 shard。选择最快且稳定的并发断点续跑全量缓存。
5. 运行 audit；只有 train `2807/2807`、test `685/685` 才算完成。
6. 用 `PREFLIGHT_ONLY=1` 验证 `0902_prope`，不要在未被要求时占用 8 张 GPU。

不要直接把 VRS 中的鱼眼帧缩放成 224×224。缓存脚本必须继续使用项目已有的
HOT3D 官方标定/重映射链路，输出的是 `linear_pinhole` RGB。

## 为什么有一部分图片可以复用

`0901_add_hot3d_raw` 中的 raw H5 是对 HOT3D v3 录制重新切出的 120 帧窗口。
其中不少帧和旧版 HOT3D H5 指向同一个 recording 和
`meta/raw_timestamp_ns`。旧版数据已经有离线生成的 1408×1408 针孔 PNG，因此
recording 和时间戳都精确相同的帧可以直接读取旧 PNG，再统一缩放并无损编码成
224×224 PNG。

这里复用的是针孔 RGB，不是 DINO 特征，也不是相近时间帧。没有精确时间戳命中
的帧仍然必须从 VRS 解码并做鱼眼到针孔的标定变换。

已做过的统计和抽查：

- raw 数据共有 379,472 个唯一时间戳。旧版只按 timestamp 的初步统计约命中
  57.0%，但正式复用必须同时匹配 recording。
- 当前 v3 legacy 索引有 216,716 个可读的 `(recording, timestamp)` 条目，复合键
  冲突为 0；另有 34 张零字节 legacy PNG 被排除并回退到 VRS。
- 审计曾发现两个 timestamp 分别出现在两个 recording，以及一个 raw timestamp
  只命中其他 recording。受影响的两张 test PNG 已按复合键逐像素修正，另一张无
  本 recording legacy 来源的错误 PNG 已删除，等待 VRS 重建。
- raw `seq_000033.h5` 的 120 帧全部命中旧 `seq_0.h5`。
- 上述样本的 `K_fullimg` 完全一致，逐元素最大差值为 0。
- 另抽看了一张无可用 legacy 来源、此前由 VRS 生成的缓存图
  `P0001_15c4300c/56369241522782.png`：画面为正常针孔透视，方向正确，未见把
  鱼眼原图直接缩放成方形或 90 度旋转错误。

legacy 数据和已有针孔图片的位置：

```text
/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/
  mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d

/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img/hot3d
```

第二个目录在部分机器上也挂载为：

```text
/inspire/dataset/mano-hand/rgb/hot3d
```

## 缓存的数据流和几何约定

```text
raw seq_*.h5
  image_paths: hot3d-vrs URI
  raw_timestamp_ns
  K_fullimg + T_w2c_raw
          |
          +-- 时间戳命中 --> 已有 1408x1408 linear-pinhole PNG
          |
          +-- 未命中 ------> VRS + 官方 calibration --> 1408x1408 linear-pinhole RGB
                                                     |
                                                     v
                                            resize 到 224x224
                                                     |
                                                     v
                              images/<recording>/<timestamp>.png
                                                     |
                                                     v
                              manifests/<split>/seq_xxxxxx.h5
```

每个 manifest 包含：

- `image_paths`：与原样本 120 帧严格对齐的缓存 PNG 路径；
- `source_image_sizes`：每帧原始针孔画面的 `[height, width]`，当前通常是
  `[1408, 1408]`；
- `status=complete`：只有 120 帧都存在时才写入。

虽然 DINO 实际读取的是 224×224 PNG，PRoPE 对内参做归一化时必须继续使用
`source_image_sizes=1408×1408`，否则 `K_fullimg` 会被按错误的画幅解释。
`dataset/hand_dataset.py` 负责用 manifest 替换 raw VRS locator，
`model/gen_hand.py` 负责把原始尺寸传给 full-image PRoPE。

## 固定路径和预期规模

```bash
REPO_ROOT=/inspire/hdd/global_user/ky26130/gen_hand
SPLIT_ROOT=/inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1
CACHE_ROOT=$SPLIT_ROOT/sidecars/prope_rgb_png
PYTHON_BIN=/root/miniconda3/envs/genmo/bin/python
HOT3D_DEPS_ROOT=/inspire/hdd/global_user/ky26130/.local/hot3d_pack_deps
```

raw H5：

- train：2,807 个样本；
- test：685 个样本；
- 合计：3,492 个样本，每个样本固定 120 帧。

缓存按 `(recording, raw_timestamp_ns)` 去重。224×224 lossless PNG 的全量预计约
40 GiB，而不是复制 1408×1408 PNG 所需的约 0.8 TiB。

raw locator 中目前记录的旧 VRS 前缀是：

```text
/inspire/dataset/hot3d/v3/hot3d
```

旧机器上这个挂载不存在，所以当前只能预填能命中 legacy PNG 的部分。不要修改
raw H5；用 `VRS_PREFIX_REWRITE=OLD=NEW` 把 locator 映射到新机器的真实挂载。

## 远端机器执行步骤

### 1. 确认代码和数据可见

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
test -f script/cache_hot3d_raw_prope_png.py
test -f run_hot3d_raw_prope_png_cache.sh
test -f /inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1/split_manifest.json
```

如果远端不是共享 GPFS，需要先同步本文“相关实现”列出的改动以及 raw H5；不要只
复制训练 shell。

### 2. 找到 VRS 并确定前缀映射

先检查标准位置；如果不存在，只在明确的数据盘范围内查找，不要从 `/` 递归扫描：

```bash
ls -ld /inspire/dataset/hot3d/v3/hot3d/dataset
find /inspire/dataset /inspire/hdd/global_user/ky26130 \
  -path '*/dataset/*/recording.vrs' -print -quit 2>/dev/null
```

假设实际文件为：

```text
/new/hot3d/root/dataset/<recording>/recording.vrs
```

则映射写成：

```bash
VRS_PREFIX_REWRITE='/inspire/dataset/hot3d/v3/hot3d=/new/hot3d/root'
```

映射后的路径必须仍然保留 `dataset/<recording>/recording.vrs` 这一层级。

### 3. 先验证一个必须走 VRS 的样本

`seq_000016.h5` 属于此前没有 legacy PNG 的录制，当前仍缺 54 张缓存图，可用来
验证 VRS 路径和官方针孔转换。命令可断点续跑，不要加 `--overwrite`：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
export PYTHONPATH="/inspire/hdd/global_user/ky26130/.local/hot3d_pack_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"

/root/miniconda3/envs/genmo/bin/python \
  script/cache_hot3d_raw_prope_png.py \
  --split-root /inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1 \
  --cache-root /inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1/sidecars/prope_rgb_png \
  --splits train \
  --sample seq_000016.h5 \
  --vrs-prefix-rewrite \
  '/inspire/dataset/hot3d/v3/hot3d=/new/hot3d/root'
```

成功标准：日志末尾 `incomplete=0`、`failed=0`，并且 `vrs` 大于 0；同时生成：

```text
$CACHE_ROOT/manifests/train/seq_000016.h5
```

检查 manifest 和首张 PNG：

```bash
/root/miniconda3/envs/genmo/bin/python - <<'PY'
from pathlib import Path
import cv2
import h5py

root = Path('/inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1/sidecars/prope_rgb_png')
manifest = root / 'manifests/train/seq_000016.h5'
with h5py.File(manifest, 'r') as f:
    assert f.attrs['status'] == 'complete'
    assert len(f['image_paths']) == 120
    assert f['source_image_sizes'].shape == (120, 2)
    path = f['image_paths'][0]
    if isinstance(path, bytes):
        path = path.decode('utf-8')
    assert (f['source_image_sizes'][...] == (1408, 1408)).all()
image = cv2.imread(path, cv2.IMREAD_COLOR)
assert image is not None and image.shape == (224, 224, 3)
print('HOT3D PRoPE VRS smoke test passed:', path)
PY
```

最好再人工查看几张图，确认内容是正常的针孔画面，没有把鱼眼原图直接压成方形，
也没有 90 度旋转错误。

### 4. 全量断点续跑

运行前必须确认没有另一台机器同时写相同 shard。缓存 PNG 和 manifest 是原子替换，
但不要依赖跨机器、相同 PID 的临时文件名来处理并发竞争。

推荐先让原机器上的 legacy 预填任务结束，再在有 VRS 的机器上执行。下面的
`NUM_SHARDS=64` 是当前 128 CPU 核、1 TiB 内存机器的实测最优值；远端机器应根据
实际 PNG/s 对比 16/32/64 shard，不应机械照抄：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
VRS_PREFIX_REWRITE='/inspire/dataset/hot3d/v3/hot3d=/new/hot3d/root' \
NUM_SHARDS=64 \
./run_hot3d_raw_prope_png_cache.sh preflight

VRS_PREFIX_REWRITE='/inspire/dataset/hot3d/v3/hot3d=/new/hot3d/root' \
NUM_SHARDS=64 \
./run_hot3d_raw_prope_png_cache.sh start
```

只要设置了 `VRS_PREFIX_REWRITE`，`preflight` 和 `start` 都会先检查 134 个
recording 的重写后 VRS 路径；必须显示 `recordings_present=134/134` 才会启动
worker。如果新机器恰好使用 H5 中的原始标准路径、不需要 rewrite，则额外设置
`REQUIRE_VRS=1` 来启用同样的强制检查。

已有 PNG 会自动跳过，已有完整 manifest 也会跳过，所以不需要 `--overwrite`。
launcher 默认带 `--allow-incomplete`，其退出码不能代表缓存完整；它的作用是允许缺
VRS 时先预填 legacy 帧。

查看进度：

```bash
NUM_SHARDS=64 ./run_hot3d_raw_prope_png_cache.sh status
tail -f /inspire/hdd/global_user/ky26130/hot3d_prope_png_logs/shard_0.log
```

### 5. 完整性验收

全部 shard 都结束后执行：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
./run_hot3d_raw_prope_png_cache.sh audit
```

唯一通过标准是：

```text
[audit] split=train complete_manifests=2807/2807
[audit] split=test complete_manifests=685/685
```

audit 不只统计数量，还会逐窗口验证：

- manifest 路径与 raw `(recording, timestamp)` 一一对应；
- `source_image_sizes` 保持原始 1408×1408；
- VRS URI 的 recording、timestamp、stream、online calibration、CW90、focal 与
  `K_fullimg` 一致，`T_w2c_raw` 形状正确且有限；
- 所有缓存文件都有合法 PNG/IHDR 头且尺寸为 224×224。

若 manifest 数量不足，先看 shard 日志中的 `frame-failed`；不要通过关闭
`image_cache_required` 绕过问题。

### 6. 训练前检查

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
PREFLIGHT_ONLY=1 ./train_sh/0902_prope.sh
```

该检查会重新组合 Hydra 配置，确认：

- 继承 `0901_add_hot3d_raw` 的 16 个 train source 和 2 个 val source；
- regression + diffusion、normal regression input、relative-c0 camera condition；
- 8 GPU × 8 samples/GPU，global batch 64；
- 所有 3,492 个 manifest 都是 complete，且每个都有 120 个路径和
  `[120, 2]` 的原始尺寸。

只有 preflight 通过且用户明确要求后，才运行：

```bash
./train_sh/0902_prope.sh
```

## 当前状态快照（2026-09-01 UTC）

共享缓存已经由具备 VRS 挂载的机器断点补齐，并完成严格全量验收：

```text
PNG:                 379475（缓存总目录约 67 GiB）
train manifest:      2807/2807
test manifest:        685/685
final audit:         rc=0
```

PNG 数量可以略高于“命中的唯一时间戳”统计，因为缓存键是
`(recording, raw_timestamp_ns)`，同一时间戳出现在不同 recording 时会分别保存。
2026-09-01 22:24 UTC 达到全部 3,492 个 manifest，22:28 UTC 完成 audit。实时状态
仍可用以下命令复查：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
./run_hot3d_raw_prope_png_cache.sh status
```

严格 audit 已验证全部 419,040 个窗口帧引用，manifest 路径、recording、时间戳、
原始尺寸、VRS URI/K/T 几何均为 0 错误；379,475 张唯一 PNG 全部被引用，
header/224×224 尺寸错误为 0。`PREFLIGHT_ONLY=1 ./train_sh/0902_prope.sh`
也已经通过，确认 16 个 train source、2 个 val source 和完整 raw PNG cache 可被训练
入口读取。

## 2-DINO / 2-train 在线流水线（2026-09-02）

全量 PRoPE 不必让每个 DDP rank 串行执行 frozen DINO。四张 H 卡时可使用：

```text
GPU 0: frozen DINO producer -> GPU 2: train rank 0
GPU 1: frozen DINO producer -> GPU 3: train rank 1
```

producer 通过 Unix socket 接收下一批 image locator，在自己的 GPU 上生成
`(B,L,16,1024)` patch grid，再以 bf16 CPU shared-memory tensor 交给对应训练 rank。
loader 会先提交第 N+1 批再 yield 第 N 批，因此 DINO/读取解码会和主模型训练重叠。
两个 producer 在同一个训练 task 内共享一个临时 LMDB sidecar：训练第一次遇到一帧
时读图并运行 DINO，原子写入后，同一完整 locator（包括视频的 `#frame=`）在后续
batch 和 epoch 中直接复用特征；分布式训练结束后 launcher 删除整个临时目录。
同一 request 中的重复帧也只编码一次。缓存的只是 frozen DINO
patch feature 和实际解码尺寸，不缓存 `K_fullimg/T_w2c_raw`；相机射线和 PRoPE 仍按
当前样本逐次计算。

默认不维护不可回收的大块 Python RAM LRU。LMDB 使用 mmap，操作系统可能把热页留在
可回收的文件页缓存中，但内存紧张时可以回收；socket 返回的共享内存仍只保留至多一
批预取。bf16 的单帧 `16×1024` 特征约 32 KiB，HOT3D raw 的 379,475 个唯一帧约
11.6 GiB。完整 16-source 若按所有 120 帧窗口重复保存，上界约 417 GiB；locator
级去重会消除重叠窗口以及 text/recon 重复源的重复项，实际 sidecar 按训练真正遇到的
唯一帧逐渐增长。

当前 4 卡配置使用原始 15 train source、1 val source，并明确排除新增的 HOT3D
Aria-v3 raw train/test source；普通 HOT3D clip source 仍然保留。仅 GPU 2/3 构成 DDP：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
./train_sh/0902_prope_2dino_2train_h.sh preflight
./train_sh/0902_prope_2dino_2train_h.sh smoke
./train_sh/0902_prope_2dino_2train_h.sh train
```

默认卡号可覆盖：

```bash
DINO_GPUS=0,1 TRAIN_GPUS=2,3 \
  ./train_sh/0902_prope_2dino_2train_h.sh train
```

如果 DINO producer 的单批时间已经短于主模型 step（日志中约 30--40 秒对约
90 秒），两张 producer 卡的大部分时间会等待 consumer。此时可让四张 H 卡全部
加入 DDP，每卡 batch 16，并在各 rank 内运行 frozen DINO；global batch 仍为 64：

```bash
./train_sh/0902_prope_4train_h.sh preflight
./train_sh/0902_prope_4train_h.sh smoke
./train_sh/0902_prope_4train_h.sh train
```

该方案仍使用相同的 15-source/no-HOT3D-raw 数据和训练目标，但不使用任务级 LMDB
DINO sidecar；每个 epoch 都会重新计算 frozen DINO 特征。首次启动正式训练前应先
在目标 H 卡节点完成两步 smoke，并比较实际 step wall time。

launcher 启动时使用 `mktemp -d` 创建唯一目录，默认类似：

```text
/tmp/genhand_dino_sidecars/<run_tag>_XXXXXX/features_bf16.lmdb
```

可用 `DINO_SIDECAR_TMP_PARENT` 改临时盘父目录。`DINO_SIDECAR_MAP_GIB=512` 只是
LMDB 虚拟地址空间上限，不会预分配 512 GiB，`data.mdb` 随实际写入增长。
`DINO_CACHE_GIB` 默认是 0，只在不传 sidecar path、退回纯 RAM 模式时生效。
producer 日志会报告
`cache_hits/misses/writes/entries/cache_gib`，位置为
`outputs/dino_worker_logs/<run_tag>/dino_{0,1}.log`。

H 卡 producer 默认 DINO batch 256、并行解码 32。视频 locator 会按连续 16 帧
分组，一次打开 FFmpeg capture 后顺序读取；第 N+1 个解码 chunk 也会与第 N 个
DINO 前向重叠。显存不足时先把 `encoder_batch_size` 降为 128/64；共享存储读图
成为瓶颈时可在 8/16/32 间短测 `decode_workers`。`TRANSFER_DTYPE=fp32` 可做严格
特征对照，正式训练默认 bf16，因为下游本身运行 bf16 mixed precision。

本机在已有八卡训练并存的 4090 smoke 中，B=2/rank、L=120 的首次远程 DINO
由约 65.7 秒降到 6.2 秒；第二批 DINO 与约 5.5 秒主模型 step 重叠后，loader
只额外等待约 0.34 秒。该数字只验证流水线有效，不代表独占 H 卡、B=32 的正式
吞吐。smoke 完成了两个 regression+diffusion 反向 step，loss 有限，训练 rank
峰值 allocated 显存约 10.8 GiB。

本机吞吐实测如下，均使用共享 legacy 索引和单线程 worker：

```text
32 shard: 约 124 PNG/s
64 shard: 约 187 PNG/s
96 shard: 约 190 PNG/s，但系统 load 明显更高
```

因此这台 128 核机器选择 64 shard。远端跑 VRS warp 时瓶颈可能不同，仍应短测后
决定并发。当前缓存已经完整，不要再次启动导出或使用 `--overwrite`；只有缓存损坏
且经过审计确认时才应定点重建。

原机器的 legacy 预填与并发基准日志位于（远端 VRS 补齐过程未写入该目录）：

```text
/inspire/hdd/global_user/ky26130/hot3d_prope_png_logs_fast64_final
```

## 相关实现

缓存和 HOT3D 解码：

- `script/cache_hot3d_raw_prope_png.py`
- `run_hot3d_raw_prope_png_cache.sh`
- `dataset/hot3d_v3_io.py`
- `model/online_da3.py`
- `third_party/HandInfra/lib/datasets/hot3d_utils/`

缓存消费和 PRoPE：

- `dataset/hand_dataset.py`
- `dataset/batching.py`
- `script/train_minimal.py`
- `model/full_image_condition.py`
- `model/network/projective_rope.py`
- `model/gen_hand.py`
- `conf/model/gen_hand.yaml`

实验入口：

- `conf/experiment/0902_prope.yaml`
- `train_sh/0902_prope.sh`
- `conf/experiment/0902_prope_2dino_2train_h.yaml`
- `train_sh/0902_prope_2dino_2train_h.sh`

远程 DINO 流水线：

- `model/full_image_feature_prefetch.py`
- `script/full_image_dino_worker.py`
- `script/full_image_feature_prefetch_unittest.py`

回归测试：

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand
PYTHONPATH=$PWD /root/miniconda3/envs/genmo/bin/python script/full_image_prope_unittest.py
PYTHONPATH=$PWD /root/miniconda3/envs/genmo/bin/python script/online_da3_unittest.py
PYTHONPATH=$PWD /root/miniconda3/envs/genmo/bin/python script/cache_hot3d_raw_prope_png_unittest.py
PYTHONPATH=$PWD /root/miniconda3/envs/genmo/bin/python script/full_image_feature_prefetch_unittest.py
```

当前 full-image PRoPE 与远程 prefetch 合计预期 12 个测试通过。

## 不要做的事

- 不要把 raw H5 的 VRS locator 永久改写成某台机器的本地路径。
- 不要直接 resize 鱼眼帧来冒充针孔缓存。
- 不要把 `source_image_sizes` 改成 `[224, 224]`。
- 不要为尽快开训而关闭 `image_cache_required` 或跳过 audit。
- 不要对现有缓存全量使用 `--overwrite`；正常补齐是可恢复、可断点续跑的。
- 不要在未协调时让两台机器处理相同 shard。
