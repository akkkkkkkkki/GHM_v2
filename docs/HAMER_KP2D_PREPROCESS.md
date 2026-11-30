# Cached HaMeR kp2d for fusion conditioning

数据入口：`../gen_hand_offline_data/gen_hand/hamer_kp2d/{yolo,gt_aug}/{数据集}/{train,test,val}/*.h5`。
`kp2d[..., :2]` 保存原图像素坐标。预处理没有调用模型 normalize，也没有加噪。
模型读取 `cond_kp2d` 后才按同分支的 `bbx_xys` normalize；GT `kp2d` 保留用于监督。
具体 set、文件数和存储位置见入口目录的 `coverage.json`。

`script/precompute_hamer_kp2d.py` decodes the HaMeR `token_out` stored as
`f_imgseq` in each visual H5 sidecar. It reproduces HaMeR's native
`pred_keypoints_2d` using the checkpoint's MANO readout and crop camera, then
maps those coordinates back to the full image using the sidecar's bbox and
HaMeR rescale factor. It does not reproject the 3D joints with the training
package's `K_fullimg`. The output is a separate H5 with `kp2d` of shape `(L, 2, 21, 3)`:
full-image pixel x/y and a binary valid-prediction channel. Invalid joints
are zero. Hand slots are `[left, right]`. The original packages and visual
sidecars are untouched.

For the HOT3D refit training source used in the 0917 sliding10 experiment:

```bash
PY=/root/miniconda3/envs/genmo/bin/python
DATA=/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand
OUT=$DATA/hamer_native_kp2d_hot3d_refit_v1

$PY script/precompute_hamer_kp2d.py \
  --visual-dir "$DATA/hamer_yolo_h5_hot3d_gt_bipartite_reassigned_v2/hot3d/train" \
  --output-dir "$OUT/yolo/hot3d/train"
$PY script/precompute_hamer_kp2d.py \
  --visual-dir "$DATA/hamer_gtaug_h5_hot3d_left_refit/hot3d/train" \
  --output-dir "$OUT/gt_aug/hot3d/train"
```

To use this in a new experiment, add `kp2d_root` to each matching
`visual_condition.choices` entry:

```yaml
visual_condition:
  sampling: per_sample
  choices:
    - {name: yolo, type: sidecar, root: /path/to/hamer_yolo_h5, kp2d_root: /path/to/hamer_native_kp2d_hot3d_refit_v1/yolo, probability: 0.5}
    - {name: gt_aug, type: sidecar, root: /path/to/hamer_gtaug_h5, kp2d_root: /path/to/hamer_native_kp2d_hot3d_refit_v1/gt_aug, probability: 0.5}
```

The loader matches the selected visual branch and sequence key, slices both
sidecars to the same materialized window, and stores the prediction as
`cond_kp2d` for the existing normalization and fusion encoder. The package's
GT `kp2d` and `raw_kp2d` remain the targets for supervision. Missing HaMeR
predictions stay invalid; they are not filled from GT. Leave `kp2d_root` absent
to keep the legacy input behavior. For a direct HaMeR observation experiment, set the
`condition_mask.kp2d_*` corruption magnitudes to zero in the new recipe; the
existing values were calibrated for perturbing GT observations.

## Full-big preprocessing

The default batch recipe uses the saved configuration of
`0917_xperience_holoassist_full_big_no_latentact_20260917_171017`.
It preserves all 16 training sources and processes the eight reconstruction
training sources. All available evaluation caches are processed separately,
including datasets outside the reconstruction training mixture. Generation
training sources are outside the `kp2d_input_scope: reconstruction` experiment.
OakInk's overlapping source
variants share one cache; each distinct YOLO/GT-augmented visual cache gets
its own matching kp2d cache. Previously completed HOT3D refit caches are reused.

The initial train + configured-validation manifest contained 48,834 files and 12,005,148 frame entries
(a frame appears once per visual branch).

| Reconstruction data | Distinct sequences | kp2d files |
| --- | ---: | ---: |
| ARCTIC train | 270 | 540 |
| HOI4D train | 2,958 | 5,916 |
| HOT3D refit train | 1,112 | 2,224 |
| OakInk2 train, including validall | 1,518 shared | 3,036 |
| TACO train | 857 | 1,714 |
| EgoDex train | 14,386 | 28,772 |
| Raw HOT3D train | 2,807 | 5,614 |
| HOT3D refit validation | 333 | 333 |
| Raw HOT3D validation | 685 | 685 |

```bash
# Audit the source matches and write jobs.jsonl, plan.json and the experiment:
PLAN_ONLY=1 bash script/run_precompute_full_big_hamer_kp2d.sh
# Execute/restart the jobs, skipping complete matching outputs:
bash script/run_precompute_full_big_hamer_kp2d.sh
```

The generated experiment is
`conf/experiment/1008_full_big_hamer_kp2d_reconstruction.yaml`.
The physical output directory is
`../gen_hand_offline_data/gen_hand/hamer_native_kp2d_full_big_v1`.
The readable entry directory is `../gen_hand_offline_data/gen_hand/hamer_kp2d`.
Its dataset/split directories link to the physical caches. The experiment
uses these readable paths; feature roots still identify their original caches.
`plan.json` records the exact source coverage and output roots;
`result.shard_*.json` records each worker's counts and errors.
After preprocessing, `script/check_hamer_kp2d_manifest.py` checks all outputs
for matching visual sources, shapes, finite coordinates, binary validity and
zero invalid predictions, and saves `validation.json`.
Use `GPUS=0,1`, `HAMER_BATCH_SIZE=512`, or `PYTHON=/path/to/python` to override
the worker settings. This command preprocesses data; it does not start training.

Existing visual caches contain 1024-dimensional HaMeR transformer `token_out`
features, not final kp2d. Preprocessing continues the original one-iteration
HaMeR head with the checkpoint's `decpose`, `decshape` and `deccam` layers,
then evaluates MANO and HaMeR's native crop projection. The expensive image
encoder and transformer need not run again. The cached backbone/head and
decoder must use compatible original HaMeR weights; old cache metadata
records checkpoint paths and sizes, not a cryptographic fingerprint.
The validity channel indicates that a prediction could be computed, not
detector confidence or physical visibility. GT-augmented caches retain their
original GT-based crop selection; the YOLO branch uses the cached detector crops.

## Completed validation (2026-10-08)

The initial train/configured-validation batch wrote 46,610 files and reused
2,224 HOT3D refit training files. The evaluation extension wrote 18,878 files
and reused the 1,018 HOT3D YOLO test outputs already in the initial batch.
The merged manifest contains 67,712 distinct outputs, all complete.
`validation.json` records 16,045,074 frame entries and no output errors.
`loader_validation.json` records successful real-cache loading, window slicing,
normalization and GT-target preservation for all 18 reconstruction source / 
visual-choice pairs, using the actual dataset indexes.
The condition, scope, horizontal-flip and HDF5 loader suites passed 41 tests.

All available evaluation splits were processed for both YOLO and GT-aug:

| Dataset | Set | Files, both branches combined |
| --- | --- | ---: |
| ARCTIC (Full-big staging version) | test | 74 |
| EgoDex | test | 6,434 |
| H2O | test | 244 |
| HoloAssist | val | 9,780 |
| HOT3D refit | test | 666 |
| HOT3D raw | test | 1,370 |
| OakInk2 | val | 242 |
| Show3D | test | 676 |
| TACO | test | 410 |

HOI4D's existing evaluation entry selects the processed train cache. No
independent Xperience test/val package or visual cache was found locally.
The evaluation batch and all 18 dataset/branch loading checks are recorded
under `hamer_native_kp2d_full_big_v1/eval_preprocess/`.

## Training configuration

`conf/experiment/1008_full_big_hamer_kp2d_reconstruction.yaml` inherits
Full-big's model, training mixture and optimizer. Its eight reconstruction
sources use paired offline HaMeR kp2d. Both regression and diffusion retain
0.5 kp2d condition dropout; kp2d noise and artificial joint corruption are zero.
Generation training sources do not receive kp2d. Validation retains the two
configured HOT3D YOLO sources; other evaluation caches are available separately.

```bash
# Check the resolved configuration and cache paths, without starting training:
DRY_RUN=1 bash train_sh/1008_full_big_hamer_kp2d_reconstruction.sh
# Start training and its watcher together (scratch, 8 GPUs x batch 16):
EVAL_GPU=7 bash train_sh/1008_full_big_hamer_kp2d_reconstruction.sh
```

The launcher accepts additional `script/train_minimal.py` arguments, such as
`--weights-only-ckpt-path /path/to/checkpoint.ckpt` to initialize weights.
The launcher's dry-run and real-cache input checks passed; training has not
been started as part of preprocessing/configuration preparation.

## 每个 checkpoint 的两组 common70 评测

训练默认仍为 8 卡、每卡 batch 16、global batch 128。每 10,000 optimizer
step 保存一个完整 recovery checkpoint，本实验设为全部保留，避免评测队列较慢
或 watcher 重启期间，旧文件已被训练覆盖。此设置会增加磁盘占用。

训练脚本默认自动启动 watcher，不需要另开终端手动挂载。它固定
`GENHAND_RUN_TIMESTAMP`，通过训练代码的 `build_output_dir` / `build_checkpoint_dir`
获得这次实际输出路径，确认 watcher 的状态文件及进程已就绪后才启动训练。
watcher 启动失败则退出，已有 run 目录不会被复用。需要 `tmux`；watcher
独立运行，训练结束后继续处理未完成的评测队列。训练日志打印 watcher 状态
命令及 `auto_eval/metrics.csv` 路径。`AUTO_EVAL=0` 可仅启动训练。

`script/1008_hamer_kp2d_auto_eval.sh` 复用已有 watcher 的文件完整性检查、
快照、任务状态和失败重试。每个 recovery step 依次运行两组 regression：

- `hamer_native`：输入 HaMeR 原生 2D，GT 2D 保留为评分参考。
- `disabled`：关闭 kp2d condition，其他输入和 common70 序列名单相同。

两组推理及各自 official-v7/native-world 评分都成功后，才发布该 step 的完成报告。
`RUN_DIR/auto_eval/metrics.json`、`metrics.csv` 包含两组指标；每组详细的
official-v7 历史在 `RUN_DIR/auto_eval/kp2d_ablation/{hamer_native,disabled}/auto_eval/official_v7/metrics.json`。

```bash
# RUN_DIR 使用训练日志打印的实际 run_dir（带时间戳）；watcher 已自动启动。
bash script/1008_hamer_kp2d_auto_eval.sh status "$RUN_DIR"
# 训练及排队评测都结束后，可手动停止 watcher：
bash script/1008_hamer_kp2d_auto_eval.sh stop "$RUN_DIR"
# 仅在 watcher 已停止、需要恢复评测时使用：
EVAL_GPU=7 bash script/1008_hamer_kp2d_auto_eval.sh start "$RUN_DIR"
# 只打印已有 checkpoint 的评测命令，不启动推理：
bash script/1008_hamer_kp2d_auto_eval.sh dry-run "$RUN_DIR"
```

默认只使用 GPU 7，两个条件依次评测，不同时加载两个评测模型。该 GPU 仍参与
八卡训练。watcher 启动任务前要求空闲显存至少 16,000 MiB，可通过
`MIN_FREE_GPU_MIB` 调整；这是启动门槛，不是显存预留或峰值保证。训练和评测
共享 GPU 会竞争算力，是否能同时容纳需要训练运行后实测。

现有 shared-detector 的 `--ours-kp2d-source hamer` 保持旧的 3D+K 投影语义。
本实验新增 `hamer_native`，使用该评测 frontend 自己的 `f_imgseq`、bbox 和
crop rescale，与离线预处理调用同一个原生解码函数。原图像素坐标缓存为
frontend 旁的 `*.native_kp2d.pt`，通过 `cond_kp2d` 输入，只在模型入口 normalize。
首次从已有 frontend tokens 在 CPU 上解码，后续 checkpoint 复用缓存；无需
为每个 checkpoint 重跑 HaMeR 图像编码。缓存不存在时，原有 frontend 流程
仍会计算所需图像特征。不同检测框的 dataset kp2d H5 不会直接混入该 frontend。

## 可选的其他数据集全量评测

```bash
# 默认 ARCTIC staging test 全部 37 条，两组输入分别评测。
bash script/1008_hamer_kp2d_full_eval.sh dry-run "$CKPT"
bash script/1008_hamer_kp2d_full_eval.sh run "$CKPT"
# 指定可访问的 GT package 根目录后，可一次加入更多 split：
DATASETS=arctic:test,h2o:test,taco:test,oakink2clip:val \
  bash script/1008_hamer_kp2d_full_eval.sh dry-run "$CKPT" --ego-root /path/to/ego
```

全量任务目前独立启动，不放入每个 checkpoint 的 common70 队列。
2026-10-12 检查时 ARCTIC staging test 可访问，H2O、TACO、OakInk2clip 的
原 GT package 路径不可访问。它们已生成的 kp2d 缓存不能代替评测所需 GT。

验证：训练配置 dry-run、两组 common70 的实际名单 dry-run（均为 70 条、10,500 帧）、
watcher 命令 dry-run、ARCTIC 全量两组 dry-run（均为 37 条）均通过。
一条命令组合启动的 dry-run 及 6 项使用模拟训练/tmux 的启动流程测试通过；
真实训练和 watcher 没有作为这些检查的一部分启动。
当前执行环境 `torch.cuda.is_available() == False`，未启动八卡训练或 GPU 推理。
CPU 抽查 HOT3D refit/test `hot3dclip_9.h5` 前 8 帧，与已保存 GPU 解码结果最大
像素差 0.378 px、入口归一化坐标差 0.00204，validity 一致，重复读取缓存值不变；
这项抽查不代表 CPU/GPU 逐 bit 相同。
