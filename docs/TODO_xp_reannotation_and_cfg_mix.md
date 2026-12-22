# TODO: XPerience (`XP`) / `EgoDex` 粗文本重标与全量混训 CFG 防偏置备忘录

记录日期：2026-12-09

## 1. 背景与已验证实验结论（`step2a_stage2_rebal50` `7.5k` 对照）

在本机 4×L40S 的 `50:50` 降权对照实验中（基于 `NEW+ 150k` 微调 `7,500` 步，CPU 四轴反事实评测报告见 `/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/eval_rebal50_notext_7k5.md` 与 `eval_rebal50_keeptext_7k5.md`）：

- **方案 1（`notext_coarse`：将 `text120_ego_xperience` 与 `text120_ego_egodex` 设为 `force_no_text: true`）**：
  - **正向发现**：左右手切换成功率从 `50% (+101 mm)` 大幅跃升至 **`75% (+145 mm)`（历史最高）**，直接证实 `XP`（仅 `6.0%` 标明左右手）与 `EgoDex`（`0.0%` 标明左右手）的缺主语粗文本是压制全量模型左右手遵循度的主因。
  - **副作用根因**：将占生成模式 **50% 采样量** 的 `XP/EgoDex` 直接设为 `force_no_text: true` 留在 `mode=generation` 流中，会导致扩散模型的 **无条件分支（`CFG uncond`）被 `XP/EgoDex` 的单物体居中动作先验绑架**，推理做 `u + s * (c - u)` 时减歪多物体空间定位方向（导致空间目标引导跌至 `-75.9 mm`，总分 `42.5`）。
- **方案 2（`keeptext_coarse`：保留 `XP/EgoDex` 原文本，仅降采样至 `50:50`）**：
  - 保留了 `XP` 原句中的物体类别名词，未污染 `CFG uncond`，总分 `56.8`（手指局部弯曲度 `28.3 mm`），但左右手切换率仍停在 `50%`。

---

## 2. 后续待办事项（TODO，当前暂缓，待干净源 SOP 打标跑通后推进）

- [ ] **TODO 1：`XPerience` 分窗口重标 / 3D 真值辅助升级**
  - 待 `OakInk2Clip / HOT3D / TACO` 等干净多物体源按 **G2 粒度（4 秒窗口同步 + 显式左右手 + 另一只手静止约束 + 达点后 3D 动作方向）** 跑通 SOP 验证并确定最终打标 Prompt 后，再评估对 `XPerience` 进行重标（或结合窗口真值 3D MANO 位移自动注入真实活动手左右手主语与动作阶段）。
- [ ] **TODO 2：全量混训时的 `CFG uncond` 防绑架护栏**
  - 在 `XP / EgoDex` 完成精细重标之前，若需混入未重标粗文本源维持动作自然度：
    1. **禁止**把高比例（如 `>15%`）`force_no_text: true` 的单物体数据直接塞进 `text120_*`（生成模式 `CFG uncond` 分支）；
    2. 无文本动作回放优先走 `recon120_*` 分支，或在生成流中将无文本单物体源总占比严格控制在 `<= 10%~15%`，且同步挂载 3D 重投影修复后的坐标侧车 `sliding_coord_v2_reproj`。
