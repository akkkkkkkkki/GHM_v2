# GHM (`gen_hand_v2`) 实验演进与现状总览

最后更新：`2026-12-10`

---

## 一张表看懂所有实验（共 4 代）

| 代际 | 实验简称（对应对比视频列） | 初始化与步数 | 核心改动 | 当前状态 | 真实视觉效果与暴露出的问题 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第 0 代** | **`Orig v1 (380k)`**<br>（视频第 1 列） | 原版 `380k` | 原始基线 | 已完成 | 有 CFG uncond 不一致、RoPE 错位等 Bug，纯文本推理时手经常直接飞出画面。 |
| **第 1 代** | **`FullBig Scratch+Fix (380k)`**<br>（视频第 2 列） | **从零（Scratch）训满 `380k`**（16 源） | 修了 CFG/RoPE Bug，**但保留了 `30% wrist` 轨迹拐杖 + `regression` 视觉拐杖**（另有早期 13 源 `20k` 从零小探索也均已训完） | **100% 已训完** | 手稳了、不再飞出画面；**但因为训练依赖 `wrist` 拐杖，推理不给 `wrist` 时极度偷懒**（`H2O` 全程冻在原地，`HOT3D` 分不清左右手）。 |
| **第 2 代** | **`NEW 50k` $\rightarrow$ `NEW+ 150k`**<br>（视频第 3、4 列） | **从 `380k` 热启动**<br>`50k`（13 源）$\rightarrow$ `+150k`（16 源） | Route A（双向 `ScenePromptGroundingFusion` + `SinkFreeGated` + `<TGT>`）+ **彻底砍掉 `wrist` 与 `regression` 拐杖**；但沿用了旧 `SceneEncoder`（`112` 低清 + `xyz LayerNorm`） | `NEW 50k` 已完；`NEW+` 跑至 **`12.6万/15万步`**（`+100k` 权重已存，Loss 已在 `0.00611` 彻底躺平） | **目前已完成权重里效果最好的一版（第 4 列）**：在 `HOT3D`、`H2O` 多物体桌面上能肉眼切换左右手与目标。**但摸到了 3 个硬天花板**：<br>1. 老 `380k` 记忆 + `ARCTIC` 未降权 $\rightarrow$ 见木电脑/圆桌布必出双手；<br>2. `112` 低清 + `xyz LayerNorm` 洗掉真实深度 $\rightarrow$ 复杂动词在离物体 25cm 半空“隔空捏空气”；<br>3. 热启动底座惰性 $\rightarrow$ `<TGT>` Visual Prompt 几乎没吃上力。 |
| **第 3 代<br>（主攻场景中心，已排除 `EgoDex` 纯 KP 集）** | **版 1 (`v3a`)**：`pilot_scene_v3a_hi224_noln`<br>~~**版 2 (`v3b`)**~~：`pilot_scene_v3b_hi224_noln_heatmap_dyn`（`57k` 已停，保留 `50k` 权重）<br>**版 3 (`v3c`)**：`pilot_scene_v3c_hi224_noln_future_heatmap`<br>**版 4 (`v3d`, 新！无 3)**：`pilot_scene_v3d_hi224_noln_future_heatmap_ungated`<br>**版 5 (`v3e`, 新！加 3)**：`pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d` | **从零（Scratch）各训 `100k`**<br>（13 源纯 MANO 集，**不含 `EgoDex` 与 `Xperience`**） | - **版 1 (`v3a`)**：去拐杖 + Route A + `SceneEncoder` 升 `224` 高清 + **去 `xyz LayerNorm` 保米制深度**<br>- ~~**版 2 (`v3b`)**~~：混入全噪声步 `transl_c0_vel=1.5` 手腕平滑 + 全帧热力图（`50k` 后反弹，已停）<br>- **版 3 (`v3c`)**：去掉全部手腕平滑项 + **仅监督未来活跃手接触热力图（`t>=24`、剔除 `<3.5cm` 静止手，`w=0.04`）** + `ARCTIC 0.25`<br>- **版 4 (`v3d`, 仅改点 1、不加点 3)**：在 `v3c` 基础上**去掉外层全零残差门控恢复 `1.0` 标准残差连接** + **1D gate/scale/norm 免 `weight_decay`**（解决之前所有 Route A 版本门控被锁死在 `~0.02` 的瓶颈；不动第 0 帧 Scene RGB）<br>- **版 5 (`v3e`, 点 1 + 点 3 消融)**：在 `v3d` 基础上**增加热力图可微米制 3D 接触目标锚点读出**（第 0 帧零扰动斜坡 `r(0)=0 -> r(24)=1` 直注双手运动流 + 2 个 3D 锚点 Token 注入 `target_cross_attn`） | - **版 1 (`v3a`)**：**100% 已训完 `100k`**<br>- **版 3 (`v3c`, `robot-body 8×H100`)**：**运行中 `~65.5k / 100k`**<br>- **版 4 (`v3d`, `robot-dna 8×H100`)**：**已进卡运行中 (`job_running`, `0.96 it/s`)** + 另两池高优备份在排<br>- **版 5 (`v3e`, `具身大模型 8×H200`)**：**已进卡运行中 (`job_running`, `0.96 it/s`)** + 另两池高优备份在排 | - **`v3c (50k)` 实测**：修好了 `ARCTIC` 单手左右切换、`H2O #310` 四动词精细动作（消除了 `v3b` 奇怪浮空 lift），且热力图在 `OakInk2 #1` 上已能精准点出白瓶 vs 红苹果；**但诊断发现外层零初始化 CA 门控被 AdamW `weight_decay` 锁死在 `~0.02`（仅 2% 权重），导致 `OakInk2` 轨迹仍走同一套平均收回趋势**。<br>- **`v3d` vs `v3e`** 正面消融“解开 `1.0` CA 残差后，是否还需要显式 3D 接触锚点直通运动流（点 3）”。 |

---

## 第 3 代（`v3a / v3b / v3c`）使用的 13 源数据集清单（已完全排除纯 KP 监督的 `EgoDex`）

- **已排除的数据源**（相比 16 源 `full_big`）：
  1. **`text120_ego_egodex` + `recon120_ego_egodex`（已排除！）**：该数据集 `has_mano=False`（`pose=0, shape=0`，**只有 KP 关键点监督、无真实 MANO 参数**），在第 3 代所有实验（`v3a / v3b / v3c`）中**均已被排除**。
  2. **`text120_ego_xperience`（已排除！）**：体量大（13 万条伪标片段），在快速试点集中一并排除。
- **当前保留的 6 大类（13 个源）—— 100% 全部具备完整 MANO (`pose + shape + global_orient + transl`) 监督**：
  1. **`OakInk2Clip`**（光学动捕真值 MANO）：`text120_ego_oakink2clip` (`27,254`) + `recon120_ego_oakink2clip` (`4,277`) + `recon120_ego_oakink2clip_validall` (`4,277`)
  2. **`HoloAssist`**（HaMeR + DA3 深度尺度对齐 MANO，`has_mano=True`）：`text120_ego_holoassist_no_latentact_tasks_test` (`16,494`)
  3. **`HOI4D`**（真值 MANO）：`text120_ego_hoi4d` (`11,270`) + `recon120_ego_hoi4d` (`4,481`)
  4. **`TACO`**（光学动捕真值 MANO）：`text120_ego_taco` (`4,970`) + `recon120_ego_taco` (`1,661`)
  5. **`HOT3D`**（真值/重拟合 MANO）：`text120_ego_hot3d_hamer_v4` (`4,448`) + `recon120_ego_hot3d_hamer_v4` (`4,448`) + `recon120_ego_hot3d_aria_v3_raw_train` (`2,807`)
  6. **`ARCTIC`**（光学动捕真值 MANO）：`text120_ego_arctic`（原始 `15,212` 窗；`v3a` 取 `0.035`，**`v3c` 恢复为温和的 `0.25` 即 `~3,803` 窗/轮**）+ `recon120_ego_arctic`（`1,636` 段，`v3c` 取 `0.50`）

---

## 当前集群在线任务清单（两版主线 100% 并行在训，多余排队副本均已回收）

- **已归档收尾的任务**：
  - 第 2 代 `NEW+`（`+100k` 权重已存于 `outputs/gen_hand_v2_pilot_mirror/step2a_cont50k_fullbig_150k_seed42/milestones/step00100000_weights_only.ckpt`）；
  - 第 3 代 版 1 `v3a`（**已 100% 训满 `100k` 正常收工！** `15k/25k/40k/50k/75k/100k` 全套里程碑权重已完整保存在 `outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3a_hi224_noln_scratch100k_seed42/milestones`）；
  - 第 3 代 版 2 `v3b`（跑至 `57k` 已停机，`40k` 与 `50k` 精简权重已完整保存在 `outputs/gen_hand_v2_pilot_mirror/pilot_scene_v3b_hi224_noln_heatmap_dyn_scratch100k_seed42/milestones`）。
- **当前在线的 3 个第 3 代主任务已全部进卡并行在训（共 24 张 H100/H200 100% `job_running` + 三池全覆盖高优备份，均 `priority=20`）**：
  1. **版 3 (`v3c` 从零 100k — 完整对照基线，保留旧零门控)**：
     - **`具身本体 / robot-body (8×H100)`：`job-3864f8fa-d0ba-404a-833d-07ab53d6e995`（运行中 `job_running`，当前 `~65.5k / 100k` 步，`0.96 it/s`）**
  2. **版 4 (`v3d` 从零 100k — `v3c` + 仅改点 1：解开 CA 零门控恢复 `1.0` 残差 + 1D gate/scale 免 `weight_decay`，不加点 3)**：
     - **主运行：`robot-dna (8×H100)`：`job-154aa666-d619-41eb-9a60-52b82ff6fec4`（已进卡运行中 `job_running`！`0.96 it/s`）**
     - 三池高优防断备份（带 `race_owner` + `console.log` 心跳互斥锁，主任务存活时若排到会自动 0 秒退出释放卡，主任务意外中断则自动续训）：`job-3dec58ba-76ae-4fd5-96ce-abf8e744f44c`（`具身大模型 8×H200`, `prio=20`）、`job-5681f1fb-32a8-4184-95a8-2f0273de26dd`（`robot-body 8×H100`, `prio=20`）
  3. **版 5 (`v3e` 从零 100k — `v3d` + 点 3 消融：热力图可微米制 3D 接触目标锚点读出与第 0 帧零扰动斜坡注入)**：
     - **主运行：`具身大模型 (8×H200)`：`job-926b4ec0-c4b6-44a0-98eb-74ee1e20c9b8`（已进卡运行中 `job_running`！`0.96 it/s`）**
     - 三池高优防断备份（同带心跳互斥锁）：`job-8ec07e49-c679-4240-b458-6258ada9992f`（`robot-dna 8×H100`, `prio=20`）、`job-424db64b-a3a8-43f4-aa18-6c633062e9dd`（`robot-body 8×H100`, `prio=20`）
