# GenHand Eval 常用命令

仅适用于 `/inspire/hdd/global_user/ky26130/gen_hand` main 工作树。模型相关命令使用 `genmo` 环境。

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand

source ./prepare_eval.sh
```

`prepare_eval.sh` 统一导出 `PYTHON`、`CKPT`、`HOT3D_PACKAGE`、`HOT3D_INVISIBLE`
和 `HOT3D_YOLO`，支持 Bash/Zsh。已有的非空变量会保留；未设置 `CKPT` 时，默认使用
`0905_xperience_no_show3d_env_scene_step_lr_20260905_030619/checkpoints/recovery/step00140000.ckpt`。
每个新终端先加载一次。使用 `source`，这样变量才会保留在当前 shell 中。

切换 checkpoint 时重新加载并传入路径，后面的命令统一使用 `$CKPT`：

```bash
source ./prepare_eval.sh /path/to/another_checkpoint.ckpt
```

## 1. Main reconstruction：common70 + HandFlow W/WA

```bash
"$PYTHON" script/eval_metrics/eval_hot3d_common70.py \
  --ckpt "$CKPT" \
  --hot3d-root "$HOT3D_PACKAGE" \
  --hamer-gt-rescale-factor 1.3333333333333333 \
  --device cuda \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --output-root /inspire/hdd/global_user/ky26130/outputs/shared_detector_eval
```

输出在 `outputs/shared_detector_eval/reports/*_ours_vs_handflow.{md,json}`。主结果读取 JSON 的 `comparison.scopes.both.world_grounded_shared_yolo`。

## 2. Shared detector：HOT3D unfiltered 随机 12 条

```bash
"$PYTHON" script/eval_metrics/eval_ckpt_shared_detector.py \
  --ckpt "$CKPT" \
  --datasets hot3d:test \
  --num-seqs 12 \
  --seed 20260626 \
  --skip-hot3d-filter \
  --hot3d-root "$HOT3D_PACKAGE" \
  --hamer-gt-rescale-factor 1.3333333333333333 \
  --device cuda \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --output-root /inspire/hdd/global_user/ky26130/outputs/shared_detector_eval
```

`--skip-hot3d-filter` 表示不使用原来的 77 条 HOT3D test 可见序列名单，而是从完整 test split 抽样。

## 3. Reconstruction 可视化

### Direct vs C0、no fusion

```bash
PYTHON="$PYTHON" bash script/run_hot3d_reconstruction_direct_vs_c0_no_fusion.sh \
  --ckpt "$CKPT" \
  --hot3d-root "$HOT3D_INVISIBLE" \
  --gpus 0,1,2,3,4,5,6,7 \
  --test 90,115,157,100,200,10,65,50,250 \
  --no-train \
  --visual-sidecar-root "$HOT3D_YOLO"
```

### Regression vs DDIM-1/2/5

```bash
PYTHON="$PYTHON" bash script/run_hot3d_reconstruction_regression_vs_ddim.sh \
  --ckpt "$CKPT" \
  --hot3d-root "$HOT3D_INVISIBLE" \
  --gpus 0,1,2,3,4,5,6,7 \
  --steps 1,2,5 \
  --test 90,115,157,100,200,10,65,50,250 \
  --no-train \
  --visual-sidecar-root "$HOT3D_YOLO"
```

## 4. Generation 可视化

默认输出 Web viewer：预测 MANO 序列和 GT wireframe 均变换到第 0 帧相机坐标，并显示在静态第 0 帧点云中。旧的 RGB overlay MP4 可通过 `--visualization overlay` 保留，二者都需要时使用 `--visualization both`。

```bash
PYTHON="$PYTHON" \
HOT3D_YOLO_VISUAL_SIDECAR_ROOT="$HOT3D_YOLO" \
bash visualize_generation_samples.sh \
  --ckpt "$CKPT" \
  --datasets hot3d:test,oakink2clip:val,taco:test,h2o:test,hoi4d:train,arctic:test \
  --samples-per-dataset 16 \
  --tasks generation,generation_wrist \
  --visualization web \
  --visual-condition yolo \
  --hot3d-root "$HOT3D_PACKAGE/hot3d" \
  --gpus 0,1,2,3,4,5,6,7 \
  --parallel 8 \
  --packages-root /inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego
```

`HOT3D_YOLO_VISUAL_SIDECAR_ROOT` 只覆盖 HOT3D；也可使用
`--hot3d-yolo-sidecar-root "$HOT3D_YOLO"`。其他数据集继续使用共用
`hamer_yolo_h5`，ARCTIC 使用 staging sidecars。不要把仅含 HOT3D 的目录赋给
共用的 `YOLO_VISUAL_SIDECAR_ROOT`，否则其他数据集会在抽样阶段报错。
可先追加 `--dry-run` 检查抽样清单、各数据集的 sidecar 路径和两种任务的命令。
`--ckpt`（别名 `--ckpt-path`）直接接收 checkpoint 路径，自动识别所属 run；
相对路径从执行命令时的目录解析。`checkpoints/recovery/step*.ckpt` 会向上找到
run 的 `resolved_config.yaml`，输出目录名为 `<run>__step00140000`。
更换 checkpoint 时使用 `source ./prepare_eval.sh /path/to/checkpoint.ckpt` 更新 `$CKPT`。

原来的 run/epoch 方式仍支持：将 `--ckpt ...` 替换为
`--run-name 0902_add_hot3d_raw_refit_20260902_162019 --epochs 24`。
也可使用 `--run-name NAME --checkpoints recovery/step00140000.ckpt`。
直接路径与 run/epoch 两种选法不能混用。

每个 checkpoint/task 的入口位于：

```text
OUT_ROOT/<dataset>/<split>/<run>__<checkpoint>/<task>_contact_viewer/index.html
```

浏览器需要通过 HTTP 读取二进制点云；评测结束会打印入口和启动命令，也可手动运行：

```bash
"$PYTHON" -m http.server 8000 \
  --directory /inspire/hdd/global_user/ky26130/outputs/eval_out_generation_samples
```

对于已经生成过 MP4、且仍保留 `.work/generation` cache 的结果，无需重新 inference：

```bash
PYTHON="$PYTHON" bash visualize_generation_web.sh \
  /path/to/dataset/split/run__checkpoint
```

该入口默认自动发现并导出 `generation` 和 `generation_wrist`。也可限制序列、任务，或导出后直接启动服务：

```bash
PYTHON="$PYTHON" bash visualize_generation_web.sh \
  /path/to/dataset/split/run__checkpoint \
  --tasks generation \
  --seq 1,57,213 \
  --serve --port 8000
```

也可以直接传 checkpoint。脚本会在 `outputs/eval_out_generation_samples` 中查找 manifest 里使用该 checkpoint 的全部历史 eval roots，并统一导出；它不会重新运行 inference：

```bash
PYTHON="$PYTHON" bash visualize_generation_web.sh "$CKPT"
```

例如，直接把 sliding10 epoch04 已有的 generation cache 批量转换为 Web viewer：

```bash
PYTHON="$PYTHON" bash visualize_generation_web.sh \
  /inspire/hdd/global_user/ky26130/outputs/runs/0903_add_hot3d_raw_refit_sliding10_20260903_182724/checkpoints/epoch04-val_loss_total1295.3112.ckpt
```

该 checkpoint 当前会匹配 `hot3d/test`、`oakink2clip/val`、`taco/test`、`h2o/test`、`hoi4d/train` 和 `arctic/test` 六个已有 eval root。正式导出前可追加 `--dry-run` 检查匹配目录和命令。

已有 rollout 只重画 best/median comparison：

```bash
"$PYTHON" hand_eval/scripts/visualize_existing_generation_rollouts.py \
  --manifest /path/to/generation_manifest.json \
  --report /path/to/report.json \
  --output-dir /path/to/comparison_visualizations
```

## 5. Generation 指标

```bash
"$PYTHON" hand_eval/scripts/run_generation_metrics.py \
  --genhand-root /path/to/genhand_rollouts \
  --latentact-root /path/to/latentact_rollouts \
  --genhand-fps 30 \
  --latentact-fps 5 \
  --gt-fps 30 \
  --output-dir /path/to/generation_metrics \
  --best-of 20 \
  --closest-frames 20 \
  --resample-frames 120 \
  --aggregate-hands right
```

oracle-wrist 比较 Hand-MDM 时使用 `--mdm-root` 和 `--mdm-fps`。详细指标定义见 [hand_eval/README.md](../hand_eval/README.md)。

## 6. HOT3D infill

脚本当前的默认 epoch99 checkpoint 已不存在，必须显式填写：

```bash
INFILL_LABEL=my_checkpoint_infill

./script/hot3d_infill status --ckpt "$CKPT" --label "$INFILL_LABEL"
./script/hot3d_infill model --ckpt "$CKPT" --label "$INFILL_LABEL" --gpus 0,1,2,3,4,5,6,7
./script/hot3d_infill metric --ckpt "$CKPT" --label "$INFILL_LABEL" --anchor-scope all
./script/hot3d_infill compare-hawor --ckpt "$CKPT" --label "$INFILL_LABEL" --anchor-scope all
./script/hot3d_infill vis --ckpt "$CKPT" --label "$INFILL_LABEL" --seq 216
```

顺序是 `model → metric → compare-hawor`；`vis` 按需运行。
