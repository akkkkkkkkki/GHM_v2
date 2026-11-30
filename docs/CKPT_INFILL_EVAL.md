# 不可见帧 regression → DDIM-2 评测

入口：`bash script/run_hot3d_ckpt_infill.sh`，在 `gen_hand` 下运行。

```bash
# 读取某个 run 当前保留的最新 step checkpoint，先检查配置、输入和缺失 mask
bash script/run_hot3d_ckpt_infill.sh \
  --run-dir /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547 \
  --check-only

# 指定 checkpoint，小规模端到端验证（包括计分）
bash script/run_hot3d_ckpt_infill.sh \
  --ckpt /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547/diagnostics/step00100000.ckpt \
  --device cuda:0 --limit 1

# 完整评测：去掉 --limit；多个 --ckpt / --run-dir 会依次评测
bash script/run_hot3d_ckpt_infill.sh \
  --run-dir /inspire/hdd/global_user/ky26130/outputs/runs/0906_xperience_no_show3d_sliding10_frame_scene_20260907_100547 \
  --device cuda:0
```

默认不启动 watcher；`--run-dir` 只选择启动时现存的最新 step checkpoint。
支持 `--steps`（默认 2）、`--seed`（默认 1234）、`--seq 0 1`、
`--phase infer|score|all`、`--force`。正在轮转的 recovery checkpoint 建议先保留一份，
然后用 `--ckpt` 指定稳定路径。预检只检查配置/输入；实际推理还会验证权重加载完整性。

## 默认协议

复用旧 `epoch29 / ddim2_seed1234` 冻结的 strict-cleared GT-aug HaMeR 输入及
`common_right_manifest.json`：79 个 HOT3D/test 片段、108 个右手不可见 gap、
1,485 个 hand-frame，gap 长度不超过 60。这是旧 Ours/HaWoR 共同可评测集合，
不是全部 off-image 帧，也不是 common70。保留这个集合是为了与旧指标对照。
可用 `--manifest`、`--input-run`、`--input-prediction-name` 指定另一套已冻结且
已经严格清空不可见条件的输入；计分 GT 用 `--gt-root`（默认 v7/raw-right）。

1. 输入中的不可见 hand slot 的 `f_imgseq`、bbox、kp2d 和相应 mask 必须为零。
2. 使用每个 checkpoint 自己的 `resolved_config.yaml` 跑 regression。
3. 以实际可用 crop/bbox 的 hand-frame 为 known mask，把 regression x0 加噪后
   放入 DDIM 初始状态；每一步将该 mask 上预测的干净 x0 替换为 regression x0。
   其余 slot 联合采样，DDIM 默认 2 步、eta=0，序列种子为 `1234 + seq`。
4. `cam0_prev_go_abs_transl` 使用缺口左侧可见 regression GO 作单锚点向前积分；
   左侧缺失时使用右侧向后积分。`cam0_abs_go_abs_transl` 直接用 absolute-GO 预测，
   不要求旧 delta 字段。两者都使用每帧预测的绝对 `transl_c0`，不修补端点。
5. 只对冻结 gap 计分。沿用旧 `probe_hot3d_invisible_masks.py` 的逐 gap 指标：
   W 用前两帧拟合 Sim(3)（单帧 gap 用一帧）；WA 用整个 gap 拟合；按 hand-frame 加权。

`run_hot3d_diffusion_inpaint_model.py` 保存的 `pred_geom_c` 来自 regression，
而 `decode_dict` 来自 clamped diffusion。新入口专门由 diffusion 解码参数生成
不可见帧世界坐标 geometry，再计分，避免误把 regression camera geometry 当作 infill。

现有自动评测中 `ours_infill_oraclebbox` 是 detector prediction + 缺失 bbox 的 GT 替换，
`--ours-inference-mode diffusion` 是全序列 diffusion；`offimage_native_c0` 是对已有
native-C0 prediction 重新计分。它们都不同于这里的 regression-clamped DDIM 协议。

## 输出及适配范围

默认输出根：`/inspire/hdd/global_user/ky26130/outputs/hot3d_ckpt_infill/`。
每个 checkpoint 独立目录包含推理输出、每序列输入审计、权重加载检查、仅 gap 的
world geometry、`selection_*_metrics.json` / `.md`、summary JSON。
`batch_*.json` 汇总一次调用的所有 checkpoint。`--limit` 的报告会记录实际子集数量。

复用检查覆盖 checkpoint 路径/大小/修改时间、配置、输入内容、推理代码、种子及步数。
原训练、自动评测和旧缓存保持原状。非有限预测或覆盖缺失会报错，不会按预测质量缩小
评测集合。GPU 由 `--device` 或 `CUDA_VISIBLE_DEVICES` 选择，脚本不会自行抢占/停止任务。

0905/0906 系列的 delta-GO，以及 0907/0908 absolute-GO 配置都保留了 regression +
diffusion 两个训练分支，可走此协议。其他表示（例如旧 velocity/local-delta 或仅 regression）
会在预检中拒绝，需要另行适配。架构可运行不代表 DDIM-2 一定优于 regression；指标必须
在相同输入、mask、GT 和锚点口径下比较。
