# `gen_hand_v2` Text 有效性快速验证 SOP 与历史实验全量诊断手册

> **目标**：解决“现有数据集文本质量不理想、准备重标多种粒度文本与 Visual Prompt，但此前改模型（Scene / 删 Wrist / `<TGT>` / MMDiT / 380k 热启动）后 Text Following 依然一般，导致无法建立可信验证闭环”的核心痛点。
>
> 本手册由 **根因取证诊断（Part 1）**、**三大设计决策规范：Visual Prompt / Text 粒度 / 快速训练策略（Part 2）** 与 **2 小时端到端可执行 SOP 工具链及量化验收标准（Part 3）** 三部分组成。所有配套脚本均位于 `gen_hand_v2` 独立新增文件中，**零改动**现有 `model/`、`dataset/runtime/`、`training/` 指纹文件，评测默认在 **CPU (`CUDA_VISIBLE_DEVICES=""`)** 上约 2 分钟/模型完成。

---

## Part 1：为什么之前改了模型，Text Following 效果依然一般？（6 大实测根因）

我们在同一套严格对齐 `AGENT.md` 主口径（**提供真实首帧 `with_mano0`、固定首帧 RGB-D 场景 $S_0$、固定 120 帧静态首帧相机坐标系、同一场景所有反事实 Prompt 共享完全相同的初始高斯噪声 $x_T$、纯去手腕生成态**）的四轴反事实基准（`script/sop_eval_text_effectiveness.py`）上，对 4 个代表性历史 Checkpoint 进行了 CPU 实测校准：

### 1.1 四代历史 Checkpoint 四轴反事实校准记分牌（CPU 实测基线锚点）

完整 JSON / Markdown 报告见：
- `/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/calibration_scoreboard.md`
- `/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/calibration_scoreboard.json`

| 模型世代 / Checkpoint | 训练步数 | **`SOP_TextScore`** | 综合判定 | Axis-1 左右手切换率 (对称位移差 / 非活动手漂移) | Axis-2 纯文本目标引导 | Axis-2 `<TGT>` 点引导 | Axis-2 Deictic `"object A"` + `<TGT>` | Axis-3 五动词物理规则通过率 (位置/旋转分离度) | Axis-4 反先验破除率 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gen-0: Orig v1** (`0917`, 380k) | 380k | **46.5 / 100** | `FAIL_REJECT` | **0%** (`-1 mm` / 漂移 `344 mm`) | **`+64.5 mm`** (100%) | `+10.5 mm` (67%) | — | 60.0% (9/15, `109 mm` / `28°`) | 0% |
| **Gen-1: FullBig Scratch+Fix** (修首帧遮罩 Bug, 380k) | 380k | **25.9 / 100** | `FAIL_REJECT` | **0%** (`-3 mm` / 漂移 `275 mm`) | `-8.2 mm` (67%) | `-8.1 mm` (67%) | — | 53.3% (8/15, `73 mm` / `13°`) | 0% |
| **Pilot: Exp 2-A Route-A Scratch** (13-src 从头训 20k) | 20k | **47.4 / 100** | `FAIL_REJECT` | 25% (`+12 mm` / 漂移 `113 mm`) | `-19.9 mm` (0%) | **`+41.7 mm`** (100%) | **`+57.6 mm`** | 33.3% (5/15, `120 mm` / `17°`) | 33% |
| **Gen-2: NEW+ Warm380k + NoWrist** (16-src 续训至 150k) | 100k (+50k) | **62.7 / 100** | `PARTIAL_BOTTLENECK` | **50%** (**`+101 mm`** / 漂移 `166 mm`) | `+6.6 mm` (67%) | `+23.0 mm` (100%) | **`+16.7 mm`** | **66.7%** (10/15, **`187 mm`** / `24°`) | 33% |

这张记分牌把过去几周所有看似矛盾的现象一次性全部串通了：

---

### 1.2 六大深层根因（附代码、权重与磁盘侧车实测证据）

#### 根因 1：`380k` 热启动“零门控饥饿陷阱”（直接解释为什么 `NEW+ 150k` 的 `<TGT>` 视觉提示反而退化）
直接检查磁盘 Checkpoint 的 `state_dict` 权重（`2A Scratch 20k` vs `NEW Warm380k 50k` vs `NEW+ 150k`）：

| 关键门控参数 | 初始化值 | **Exp 2-A 从头训 20k 步** | **NEW 热启动 50k 步** | **NEW+ 续训至 150k 步 (+100k 步)** | 诊断结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `target_extractor.splice_gate` | `0.1000` | **`0.32982`** | `0.21418` | **`0.21485`** (10 万步仅动了 `+0.00067`!) | 热启动后门控完全冻结 |
| `text_ca_layers.10.gate_target_attn` (`mean_abs`) | `0.0000` | **`0.02930`** | `0.01026` | **`0.01335`** (比 20k 从头训小 **2.2 倍**!) | 跨注意力门控长期饥饿 |
| `target_cross_attn.head_gate_proj.bias` (12 层均值) | `0.0000` | 正向激活 | `-0.008` | **`-0.009 ~ -0.014`** (全层漂移为负!) | 门控主动关闭 `<TGT>` 通路 |

- **机理解释**：`380k` 主干已经形成了极强的 `Scene + MANO0 -> 去噪轨迹` 捷径，此时去噪残差梯度很小；以 `lr=5e-5` 热启动并挂载零初始化的 `gate_target_attn`，再加上全量 16 数据源中 `<TGT>` 有效样本占比不足 `0.5%`，导致门控梯度完全饿死。
- **记分牌印证**：仅从头训 20k 步的 `Exp 2-A` 在 `Deictic "object A" + <TGT>` 上就达到了 **`+57.6 mm`** 目标牵引力，而热启动训了 150k 步的 `NEW+` 反而跌到了 **`+16.7 mm`**！
- **SOP 铁律**：验证新 Text 或新 Visual Prompt 机制时，**Stage-1 筛选必须从头训练（From-Scratch，高纯度小步数 12k steps）**，绝不能用 `380k` 低学习率热启动做机制筛选！

#### 根因 2：训练流严重稀释（`<0.5%` 有效 `<TGT>`）+ `window_start > 0` 侧车坐标静默断层（`0.0%` 覆盖！）
我们对工作区全部 9 个数据集及 `sliding_coord_v1` / `sliding_interleaved_prompt_v1` 侧车做了全量扫描（报告见 `preflight_workspace_audit.md`）：

| 数据源 | 序列数 | 滑窗数/序列 | 显式左右手% | 物理动作动词% | **`window_start=0` `<TGT>` 有效率** | **`window_start>0` `<TGT>` 有效率** | **全滑窗 `<TGT>` 总覆盖率** | 早/晚滑窗运动方向余弦 | 数据集手别熵 (bits) | Stage-0 门禁 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `taco` | 857 | 5.2 | 100.0% | 99.0% | 97.6% | **96.9%** | **97.1%** | `+0.300` | 0.47 | **PASS** |
| `hot3d` | 1,112 | 4.0 | 100.0% | 93.0% | 92.0% | **`0.0%` (断层!)** | **23.2%** | `+0.317` | 0.76 | **WARN** |
| `oakink2clip` | 1,518 | 32.3 | 100.0% | 86.0% | 34.4% | **44.2%** | **43.9%** | **`-0.053` (反向!)** | 1.51 | **FAIL** |
| `hoi4d` | 2,957 | 1.9 | 100.0% | 98.0% | 32.4% | **`0.0%` (断层!)** | **17.2%** | `+0.450` | **`0.00` (全右手)** | **WARN** |
| `arctic` | 270 | 58.2 | 100.0% | 89.0% | 100.0% | **`0.0%` (断层!)** | **1.8%** | **`+0.013` (正交!)** | **`0.00` (全双手)** | **WARN** |
| `h2o` | 569 | 1.0 | 100.0% | 81.0% | — | — | — | — | 0.97 | **WARN** |
| `holoassist` | 17,470 | 1.0 | **`0.0%`** | 69.0% | — | — | — | — | 1.34 | **FAIL** |
| `egodex` | 14,386 | 19.0 | **`0.0%`** | **`8.0%`** (59% 空洞词) | — | — | — | — | `0.00` | **FAIL** |
| `xperience` | 132,591 | 18.2 | **`6.0%`** | 65.0% | — | — | — | **`+0.009` (正交!)** | 1.17 | **FAIL** |

- **双重暴击**：
  1. 在 `NEW+ (150k)` 的 16 数据源中，`xperience`（~242 万窗口，仅 `6%` 标左右手）+ `egodex`（`0%` 左右手、`59%` 为 `manipulate/interact` 空洞词）+ `holoassist`（`0%` 左右手，`"pull gopro"` 两词短语）占了 **>95% 的训练样本**！直接把 `Orig v1` 原本具备的纯文本目标定位能力从 `+64.5 mm` 冲垮到了 `+6.6 mm`！
  2. 即便在剩下的 5 个干净数据源里，`hot3d`、`hoi4d`、`arctic` 的侧车只生成了 `frame 0` 的坐标，**所有 `window_start > 0` 的滑窗坐标有效率都是 `0.0%`**（`arctic` 总滑窗覆盖率仅 `1.8%`，`hot3d` 仅 `23.2%`），导致 `NEW+` 每个 batch 中真正带 `<TGT>` 监督的样本跌破 **`0.49%`**！

#### 根因 3：`stride=10 + consistent_text=true` 滑窗时序错位（Text-Motion 一对多均值坍缩的头号元凶）
- 当前训练把一整段长视频（如 `OakInk2Clip` 平均 261 帧 / `32.3` 个滑窗，`ARCTIC` 688 帧 / `58.2` 个滑窗）的**同一句全局文本**原封不动贴到每一个 120 帧滑窗上。
- 实测 `OakInk2Clip` 中：**`17.6%` 的滑窗手部总位移 `< 5 cm`（处于静止等待或收尾状态）**，却依然挂着 `"reaches forward and lifts..."`；更致命的是，同一条序列早期窗口（伸手靠近/拿起）与晚期窗口（放下/缩回）在**完全相同的 Text 条件**下，3D 净位移方向余弦相似度为 **`-0.053`（近乎完全正交甚至反向）**！
- 在扩散去噪损失 $\mathcal{L} = \|x_0 - \hat{x}_\theta(x_t, S_0, T)\|^2$ 下，同一句 $T$ 同时对应“向上拿”、“静止不动”、“向下放”三种互斥轨迹时，网络的最优贝叶斯解就是输出条件期望 $\mathbb{E}[x_0 \mid S_0, T]$——表现为**动作犹豫、幅度减半、动词区分度模糊**。

#### 根因 4：为什么修了首帧遮罩 Bug（`Gen-1 FullBig Scratch+Fix`）后 Text 分数反而从 `46.5` 跌到 `25.9`？—— 条件互信息 $I(M; T \mid S_0)$ 捷径吞噬
- 在 `Gen-0 Orig v1` 中，由于历史 Bug 导致部分生成样本首帧图像被遮罩，模型被迫依赖文本名词去猜目标位置（因此 Pure Text 达到 `+64.5 mm`）；当 `Gen-1 FullBig Scratch+Fix` 修掉该 Bug 使首帧 $S_0$ 100% 可见，且同时喂入 `95%` 低信息量文本（`XP/EgoDex`）和 `text_wrist_scene=0.75` 的手腕条件时，网络立刻发现 **`S_0 + MANO0 (+ Wrist)` 已经足以低误差预测单物体场景的默认动作**，文本通道的边际互信息趋近于 0！
- 同样，`HOI4D`（`100%` 右手，`0.00 bits` 熵）和 `ARCTIC`（`100%` 双手，`0.00 bits` 熵）只需看一眼背景视觉风格（数据集 ID 捷径）就能确定哪只手动，所以 `ARCTIC` 单手反事实测试中左右手无论怎么写都照常双手各动 `~390 mm`（`calibration_scoreboard.json` 第 1313–1320 行）。

#### 根因 5：哪些架构改动是对的、哪些踩坑了？（历史尝试定性总结表）

| 历史尝试 | 实测结论 | 保留 / 废弃决策 |
| :--- | :--- | :--- |
| **删掉扩散生成态 `wrist` (`text_wrist_scene: 0.0`)** | **重大正向突破**：Axis-1 左右手切换从 `0% (-1mm)` 跃升至 **`50% (+101mm)`**，非活动手漂移从 `344mm` 减半至 `166mm`，Axis-3 四动词轨迹分离度从 `109mm` 提升至 **`187mm`**。 | **必须保留**（Stage-1 Canary 默认 `text_wrist_scene: 0.0`） |
| **Route A (`SinkFree + 3-State <TGT>`) vs Route B (`MMDiT`)** | Route A 在从头训 20k 步时 `<TGT>` 引导达 `+41.7mm ~ +57.6mm`；Route B (`MMDiT`) 虽然 `val_loss` 低 `21.6%`，但 `512` 个运动+场景 Token 在联合 Softmax 中淹没了 `15~30` 个文本 Token。 | **锁定 Route A**，废弃 Route B |
| **Scene 编码器升级 (`112px + xyz_LN` $\rightarrow$ `Scene v3a: 224px + no_xyz_LN`) vs `v3b` 手腕速度强平滑** | `112px` + `xyz_layernorm=true` 抹掉了小物体细节与真实米制深度 $Z$；`Scene v3a`（224 高清 + 去 `xyz_LN`）验证集 Loss 一路稳降（`0.0871`）且保留了精细手指动作区分度；而 `v3b` 额外加的全噪声步 `transl_c0_vel: 1.5` 手腕速度惩罚相当于强低通滤波，把手指细节抹平退化成僵硬慢抬（`val_loss` 在 40k 后反弹至 `0.1051`，`splice_gate` 跌至 `-0.058`）。 | **锁定 `Scene v3a` 作为 `sop_canary_*_v3.yaml` 底座**，剔除 `v3b` 全噪声步手腕平滑项 |
| **`380k` 热启动 (`NEW 50k -> NEW+ 150k`)** | 饿死零初始化门控（`splice_gate` 10 万步仅动 `0.00067`），且被 16-source 中 `95%` 低质文本流冲垮空间定位。 | **在 SOP 筛选阶段废弃**；改用 **12k-step 高纯度从头训 Canary** |
| **用 `val_loss/total` 选模型** | 验证集硬编码了 `force_no_text: true`！`val_loss` 越低往往代表无条件场景先验越强、越忽略文本。 | **严禁用 `val_loss` 评判 Text**；改用 Stage-2 四轴反事实 `SOP_TextScore` |

---

## Part 2：三大核心设计决策规范（Visual Prompt / Text 粒度 / 快速训法）

### 2.1 决策一：到底用什么 Visual Prompt？

| 方案 | 代表形式 | 实测表现与机制优劣 | SOP 推荐定位 |
| :--- | :--- | :--- | :--- |
| **V0: Pure Text** | `"The right hand grasps the red apple on the lower-left mat and lifts it up."` | 零推理标注负担；在物体外观高度可区分时有效（`+64.5mm`），但遇到**同类多物体、小物体或遮挡**时易混淆。 | 作为 **Canary Arm A（纯文本对照臂）**，专门检验新文本本身的语义增益 |
| **V1: Inline `<0.39,0.66>` 字符串拼入 T5** | `"grasps the red apple <0.3900,0.6600>"` | T5 BPE 把浮点数切成破碎数字子词，空间插值差（`Orig v1` 仅 `+10.5mm`），且污染语言注意力。 | **彻底淘汰** |
| **V2: Aligned Noun + `<TGT>` Visual-3D Token** | 文本保留名词 `"grasps the red apple (object A)"`，同时在指代词区间注入 2D DINO patch + 3D `xyzmap` 坐标 Token | **语义与空间双保险**：既保留名词的类别/可供性（affordance，如瓶盖可拧、杯子可倒），又给出精确 3D 靶点（`Route-A 20k` 达 `+41.7mm`，100% 胜率）。 | **主力推理与训练形态（占比 50%）** |
| **V3: Deictic `"object A"` + `<TGT>` Point/BBox** | 隐去名词 `"grasps object A"`，强制只能靠 `<TGT>` 定位 | **防止名词捷径偷懒的关键正则项**：迫使 `gate_target_attn` 必须打开（`Route-A 20k` 达 **`+57.6mm`**）。单中心点 Point 与 Tight BBox 效果接近，Point 打标成本低 5 倍。 | **主力联合训练形态（占比 30% Deictic + 50% Aligned + 20% Pure Text = `3-State`）** |

> **Visual Prompt 最终拍板**：
> 1. **主推架构**：**Route A (`3-State Interleaved <TGT>` Visual+3D Point Prompt)**（`30% Deictic + 50% Aligned + 20% Pure Text` 混合训练，推理时既支持纯文本，也支持点击一个 2D 点 `(u, v)` 指哪打哪）。
> 2. **强制侧车修复**：所有 `window_start > 0` 的窗口，必须通过 `script/sop_build_custom_text_sidecar.py` 利用相机外参 $T_{w2c}$ 将首帧 3D 靶点重投影到当前窗口起始帧相机平面 `(u_w, v_w)`（已内置实现并实测通过，把 `HOT3D` 滑窗覆盖率从 `23.2%` 直接拉回 `~100%`）。
> 3. **双臂解耦实验法**：每次测试一批新标注文本时，若想区分“是文本写得好”还是“全靠 `<TGT>` 坐标在带飞”，用 `train_sop_canary.sh --arm a`（纯文本）和 `--arm b`（`3-State <TGT>`）各跑 1.8 小时即可完全解耦。

---

### 2.2 决策二：到底标什么粒度的 Text？（黄金粒度 `G2` 与 VLM 打标规范）

我们将文本粒度分为 4 级对比：

| 粒度等级 | 定义与示例 | 为什么不行 / 为什么最佳 |
| :--- | :--- | :--- |
| **G0：极简任务短语**（当前 `HoloAssist / EgoDex`） | `"pull gopro"` / `"interact with object"` (2–5 词) | **不可用**：无左右手（`0%`）、无空间方位、无运动学方向，条件互信息几乎为 0。 |
| **G1：整段视频复合长句**（当前 `OakInk2Clip / HOT3D` 默认） | `"Both hands type on the keyboard, then lift it in midair before bringing it back down and continuing to press keys."` + 贴到全部 32 个滑窗 | **核心病灶**：跨阶段复合句（`then...before...`）贴给 4 秒（120 帧）单窗口，导致早晚滑窗运动方向反向（余弦 `-0.053`），模型学成犹豫均值。 |
| **G2：120 帧窗口同步的物理动作阶段文本（Window-Synchronized Kinematic-Phase Text）** | **`win0`**: `"Both hands press keys on the keyboard (object A) and lift it 6 cm forward and upward."`<br>**`win30`**: `"Both hands lower the keyboard (object A) back onto the desk and continue pressing keys."` | **黄金粒度（强烈推荐，18–38 词 / `<= 55` T5 tokens）**：与模型 120 帧生成视野严格 1:1 对齐，单一连贯动作阶段、方向确定、零时序冲突！ |
| **G3：逐秒微动作长文 / 外观堆砌**（`> 65` 词） | 大段描写桌布颜色、瓷器花纹、手指每一帧弯曲角度 | **有害**：超过 `77` T5 subwords 会被硬截断（把句尾关键动词切掉！），且视觉形容词堆砌分散交叉注意力权重。 |

#### G2 黄金粒度打标“五要素 + 三严禁”清单
每条 **120 帧窗口（建议按 `stride=30` 即每 1 秒抽一个锚点窗口打标，编译器自动最近邻对齐到 `stride=10`）** 的文本必须包含：
1. **显式手别角色 + 非活动手静止约束**（必选）：
   - 单手动作必须写明另一只手的状态，例如：`"The right hand ..., while the left hand rests still."`（直接把非活动手漂移压到 `< 90 mm`）。
   - 双手协同写明各自角色：`"The left hand holds object A steady while the right hand twists the cap..."`。
2. **精简目标名词 + 空间方位 / `object A` 槽位**（必选）：
   - 最多保留 **1 个区分性颜色/类别词 + 桌面相对方位**（如 `"the blue milk carton on the right"` 或 `"the blue milk carton (object A)"`），砍掉一切无关背景修辞。
3. **接触与抓握构型动词**（推荐）：
   - 用具体接触词：`pinches`（捏小盖子）、`grasps / grips`（抓握杯身）、`presses`（按压按键）、`supports from underneath`（托底）。
4. **达点后（Post-Reach）3D 物理方向与旋转动力学动词**（必选）：
   - 明确写出接触物体之后的**三维运动方向**：`lifts straight upward`（垂直上提）、`lowers and places down onto...`（下放）、`slides horizontally leftward/rightward across...`（水平推拉平移）、`tilts steeply over ... to pour`（大角度倾倒）、`twists clockwise/back-and-forth in place without lifting`（原地旋转拧动）。
5. **静止/维持窗口如实标注静止**（必选）：
   - 若该 120 帧窗口内双手最大位移 `< 5 cm` 且腕部旋转 `< 15°`，**必须如实标注为维持/静止文本**（如 `"Both hands hold steady in place near object A without lifting or sliding it."`），**严禁**把整段视频的 `"lifts up"` 贴到静止窗口上！

- **三严禁**：
  1. **严禁**跨窗口时间连词长句（`first ... then ... after that ... before returning ...`）塞进单条 120 帧窗口描述；
  2. **严禁**空洞万能动词（`use`, `manipulate`, `interact with`, `handle`, `do`）；
  3. **严禁**超过 **45 个英文单词 / 65 个 T5 tokens**（预留安全余量，确保 `trunc_77_pct == 0.0%`）。

#### 零幻觉 VLM 重标工作流：用真实 3D MANO 运动学事实锚定 VLM Prompt
直接把多模态图片喂给 VLM 打标最容易犯两个错：**① 第一视角左右手认反；② 看不出 3D 深度方向与真实位移幅度**。
我们已经写好了 `script/sop_build_custom_text_sidecar.py export-window-facts`，它会直接从 H5 真值 MANO 轨迹算出每个窗口的 **3D 硬事实 JSON**（真实活动手 `left_only/right_only/bimanual/idle_hold`、左右手厘米位移、达点后向上/向右/向前净位移 cm、手腕测地线旋转角 deg、重投影 `<u,v>` 靶点）。你在调用 VLM（Gemini / GPT-4o / Qwen-VL）重标时，直接把该窗口的起始帧 + 结束帧图像连同这段 JSON 硬事实喂给 VLM：

```text
You are annotating a 4-second (120-frame) egocentric hand-object motion window for a 3D hand motion generation model.
You are given the window start/end RGB frames and the EXACT ground-truth 3D MANO kinematic facts measured in the window-start camera frame:
- Ground-truth active hand: {active_hand_gt} (left travel: {left_travel_cm} cm, right travel: {right_travel_cm} cm)
- Post-reach 3D wrist motion of dominant ({dominant_hand}) hand: net_up={post_reach_net_up_cm} cm, net_right={post_reach_net_right_cm} cm, net_forward={post_reach_net_forward_cm} cm, horizontal_span={post_reach_horiz_span_cm} cm, wrist_rotation_span={wrist_rot_span_deg} deg
- Suggested kinematic phase: {suggested_kinematic_phase}
- Grounded target candidate(s) in window-start image: {candidate_targets}
- Reference full-clip caption (may contain other phases NOT in this window): "{existing_clip_caption}"

Write ONE concise sentence (18-35 words) describing ONLY what happens inside THIS 120-frame window:
1. Explicitly state which hand acts (matching active_hand_gt) and state that the inactive hand stays/rests still if unimanual.
2. Refer to the manipulated target as "<concise noun> <u,v>" (or "object A" if deictic) using the candidate_targets coordinate.
3. Describe the exact physical 3D action & direction consistent with the measured cm/deg facts (e.g., lift straight up, lower down, slide leftward/rightward, tilt to pour, twist in place, or hold steady if travel < 5 cm).
4. Do NOT use vague verbs ("interact", "manipulate", "use") or multi-stage clauses ("then ... before ...").
```

---

### 2.3 决策三：模型要怎么训，才能最快验证出哪种 Text 更好？

采用 **“Tier-1 高纯度快速金丝雀筛选（1.8 小时） $\rightarrow$ Tier-2 防稀释全量晋级”** 两级训练制：

1. **Tier-1：Stage-1 Fast Canary（所有文本打标 A/B 实验的标准沙盒，`12,000 steps`）**
   - **配置**：`conf/experiment/sop_canary_b_visprompt_3state_v3.yaml`（带 `3-State <TGT>`）与 `conf/experiment/sop_canary_a_puretext_v3.yaml`（纯文本）。
   - **为什么快且准**：
     - **砍掉一切无文本/烂文本噪声**：移除全部 7 个 `recon120_*` 无文本流 + `HoloAssist/XP/EgoDex`，仅保留 5 个多物体/多动词源并做源级采样平衡（`HOT3D 1.0`, `TACO 1.0`, `OakInk2Clip 0.25`, `HOI4D 0.25`, `ARCTIC 0.025`，每 epoch 约 `19.4k` 高质量窗口，`12,000 steps × batch 128 ≈ 79 epochs` 充分收敛）；若开启 `--bundle DIR --bundle-only`，甚至可以**只在一个或两个新重标数据集（如 500 条重标 `OakInk2Clip + HOT3D`）上跑 6,000–12,000 步（< 1 小时）** 直接对比 `Text_v1` vs `Text_v2`！
     - **100% 纯扩散生成模式 + 去手腕**：`train_modes: [diffusion]`、`text_wrist_scene: 0.0`、`mano0_dropout_prob: 0.5`，每一步梯度 100% 服务于 `Scene + MANO0 + Text -> Motion`。
     - **从头训练（From-Scratch）+ Scene v3b 底座**：彻底避开 `380k` 零门控饥饿陷阱，同时自带 `224px + use_xyz_layernorm=false + 3D 热图 + 动态速度/旋转 Loss`。
   - **耗时**：8×H100/H200 上 `12,000` 步仅需 **~1.6–2.0 小时**（2×L40S 上 `ACCUM_STEPS=4` 等效 `global_batch=128` 约 7–8 小时，或用 `--bundle-only --max-steps 6000` 约 3.5 小时）。
2. **Tier-2：全量模型合入时的“三条防稀释铁律”**（当某种新 Text 在 Stage-1 Canary 胜出后，合入全量模型时；关于 `XPerience / EgoDex` 后续重标与 `CFG uncond` 防绑架待办详见 `docs/TODO_xp_reannotation_and_cfg_mix.md`）：
   - **铁律 1（配比护栏）**：严禁让未重标的 `XPerience / EgoDex / HoloAssist` 占据 `>30%` 的 epoch 有效样本数！重标的高质量 G2 文本源在每个 epoch 中的有效窗口占比必须 **`>= 50%`**（通过 `train_epoch_sample_rate_by_source` 控制）。
   - **铁律 2（门控预热）**：若必须从无 `<TGT>` 的预训练权重热启动，前 `10,000` 步必须对 `target_extractor` 和 `gate_target_attn / target_cross_attn` 使用 **`5×` 主干学习率（如 `2.5e-4`）** 或直接使用包含 `<TGT>` 的从头训底座，严禁全网统一 `5e-5` 饿死零门控。
   - **铁律 3（回归保底）**：若最终 checkpoint 需要同时支持在线 HaMeR `regression` 模式，使用 `conf/experiment/sop_canary_c_dualmode_retention_v3.yaml`（`20k` 步双模态验证配方）确认回归指标无退化。

---

## Part 3：端到端可执行 SOP 操作流程与量化验收标准

### 3.1 四步闭环流水线（每批新 Text 标注的标准验证动作）

```
[新标注 JSONL]
     │
     ▼
Stage 0: 预检门禁 (CPU, 20秒) ──► script/sop_preflight_text_audit.py --mode jsonl
     │ (不达标直接打回修改 Prompt，不烧 1 分钟 GPU!)
     ▼
Stage 0.5: 零拷贝编译 Bundle (CPU/单卡, 1~3分钟) ──► script/sop_build_custom_text_sidecar.py compile-jsonl
     │ (自动生成 coord_sidecar + interleaved_sidecar + 4KB ExternalLink H5 覆盖层)
     ▼
Stage 1: Canary A/B 快速训练 (8卡 ~1.8h) ──► bash train_sh/train_sop_canary.sh --arm b --bundle <BUNDLE_DIR>
     │
     ▼
Stage 2: 四轴反事实评测门禁 (CPU, ~2.5分钟) ──► script/sop_eval_text_effectiveness.py --model ...
     │
     ▼
对照 SOP_TextScore & 四轴子分 ──► >= 72.0 PASS_PROMOTE 晋级全量重标！
```

#### Step 0（可选准备）：导出窗口级 3D MANO 运动学事实供 VLM 打标
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_build_custom_text_sidecar.py \
    export-window-facts \
    --datasets hot3d taco oakink2clip h2o \
    --max-files 200 \
    --window-stride 30 \
    --out-jsonl /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/window_3d_facts_for_vlm.jsonl
```
（实测样例已生成在 `/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/sample_window_3d_facts.jsonl`。）

#### Step 1（Stage-0 数据准入门禁，CPU 20 秒）：检查新标注 JSONL
新标注文件格式（每行一条窗口标注，`targets` 可直接复用 `export-window-facts` 导出的重投影 `uv`）：
```json
{"dataset": "oakink2clip", "package_stem": "seq_12", "window_start": 0, "caption": "The right hand reaches toward object A and lifts it straight upward while the left hand stays still.", "targets": [{"uv": [0.512, 0.438]}]}
{"dataset": "oakink2clip", "package_stem": "seq_12", "window_start": 30, "caption": "The right hand tilts object A sideways over the bowl to pour while the left hand rests still.", "targets": [{"uv": [0.495, 0.451]}]}
```
运行 Stage-0 准入审计：
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_preflight_text_audit.py \
    --mode jsonl \
    --jsonl /path/to/my_new_text_v1.jsonl \
    --out-json /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/audit_text_v1.json
```

#### Step 2（Stage-0.5 编译实验 Bundle，零原始 H5 拷贝）：
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=24 /root/miniconda3/envs/genmo/bin/python script/sop_build_custom_text_sidecar.py \
    compile-jsonl \
    --jsonl /path/to/my_new_text_v1.jsonl \
    --out-bundle /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/bundles/text_v1 \
    --prompt-style 3state \
    --device cpu
```
- 生成的 `h5_overlay/` 采用 `h5py.ExternalLink` 零拷贝链接原始图像与点云，每个 H5 仅几百 KB，但**100% 替换掉旧 H5 里的 `text_options` 与 `text_embeds`**，确保无论是 `3-State` 还是 `Pure Text` 回退分支都**零旧文本残留泄漏**！

#### Step 3（Stage-1 启动 Canary A/B 对照训练）：
先在 CPU 上跑 `--dry-run` 预检配置（5 秒完成）：
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
# 混合 5 源 Canary（未重标源自动软链继承基准侧车）：
bash train_sh/train_sop_canary.sh --arm b --bundle /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/bundles/text_v1 --dry-run

# 或者仅在当前重标的子集上做纯单源极速 A/B（加 --bundle-only）：
bash train_sh/train_sop_canary.sh --arm a --bundle /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/bundles/text_v1 --bundle-only --dry-run
bash train_sh/train_sop_canary.sh --arm b --bundle /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/bundles/text_v1 --bundle-only --dry-run
```
确认无误后在空闲 GPU 节点去掉 `--dry-run` 正式启动（支持 `--num-gpus 2|4|8`，自动换算梯度累积保持 `global_batch=128`）。

#### Step 4（Stage-2 CPU 四轴反事实评测门禁，约 2.5 分钟/模型）：
训练结束后，直接在 CPU 主机上一键跑四轴反事实打分，并与本文档的 4 个历史校准基线同表对比：
```bash
cd /inspire/hdd/global_user/ky26130/gen_hand_v2
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=28 /root/miniconda3/envs/genmo/bin/python script/sop_eval_text_effectiveness.py \
    --model "canary_text_v1_armB:sop_canary_b_visprompt_3state_v3:/path/to/run/final.ckpt" \
    --ddim-steps 10 \
    --cpu-threads 28 \
    --out-dir /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval \
    --tag eval_canary_text_v1
```

---

### 3.2 硬性量化验收标准（Acceptance Criteria）

#### Gate A：Stage-0 文本数据准入标准（开训前必须全部达标，否则不准开训）

| 检查项 | 字段名 (`sop_preflight_text_audit.py`) | **合格线 (`PASS`)** | 一票否决线 (`FAIL`) |
| :--- | :--- | :--- | :--- |
| 显式手别覆盖率 | `explicit_hand_pct` | **`>= 90%`** | `< 70%` |
| 物理运动学动词覆盖率 | `kinematic_verb_pct` | **`>= 85%`** | `< 70%` |
| 空洞动词占比 (`use/interact/manipulate`) | `vague_only_pct` | **`<= 3%`** | `> 10%` |
| T5-77 截断率 | `trunc_77_pct` | **`== 0.0%`** (平均 `<= 45` tokens) | `> 5%` |
| 静止滑窗挂运动动词冲突率 | `idle_window_contradiction_pct` | **`<= 5%`** | `> 12%` |
| 同文本早/晚滑窗 3D 方向余弦 | `early_vs_late_window_dir_cos` | **`>= +0.25`** | `< +0.15` |
| 全滑窗 `<TGT>` 有效覆盖率（Arm B） | `overall_window_coord_valid_pct` | **`>= 85%`**（含 `window_start > 0`） | `< 50%` |

#### Gate B：Stage-2 模型反事实评测晋级标准（`with_mano0` 主口径）

以当前历史最好模型 **`Gen-2 NEW+ (150k)` = `62.7 / 100`** 为基线锚点：

| 评测维度 | 核心指标 | 当前历史最佳 (`NEW+ 150k`) | **Canary 胜出晋级线 (`PASS_PROMOTE`)** | **A/B 显著更优最小增益 ($\Delta$)** |
| :--- | :--- | :---: | :---: | :---: |
| **综合总分** | **`SOP_TextScore` (0–100)** | `62.7` | **`>= 72.0`** | **`>= +5.0 分`** |
| **Axis 1：左右手独立控制 (25%)** | `hand_flip_win_pct` / `symmetric_hand_margin_mm` / `idle_hand_leak_disp_mm` | `50%` / `+101 mm` / `166 mm` | **`>= 75%`** 且 Margin **`>= +90 mm`**，非活动手漂移 **`<= 110 mm`** | Flip 率 `+25%` 或漂移 `-35 mm` |
| **Axis 2：空间目标引导 (30%)** | Arm A: `pure_text_steer_gain_mm`<br>Arm B: `aligned_point` & `deictic_point` | Pure `+6.6 mm`<br>Point `+23.0 mm` / Deictic `+16.7 mm` | Arm A: Pure **`>= +35 mm`** (胜率 `>= 80%`)<br>Arm B: Aligned & Deictic 均 **`>= +35 mm`** (胜率 `100%`) | 引导增益 **`>= +15 mm`** |
| **Axis 3：五动词物理不等式 (30%)** | `verb_rule_pass_pct` (15 条物理方向/旋转/静止规则) | `66.7%` (`10/15`) | **`>= 73.3%` (`>= 11/15`)**，且 `R1_lift` 与 `R3_pour` 必须非零通过 | 规则通过率 **`+13.3%` (`+2/15`)** |
| **Axis 4：高先验记忆破除 (15%)** | `anti_prior_pass_pct` | `33.3%` (`1/3`) | **`>= 66.7%` (`>= 2/3`)** | 至少多破除 1 个强先验场景 |

---

### 3.3 诊断速查表：如果跑完 Stage-2 某一项不达标，下一步改什么？

- **现象 1：Axis-1 左右手切换率低，或非活动手跟着乱动（`idle_hand_leak > 130 mm`）**
  - **病因**：文本漏写了非活动手静止约束，或单手数据源（如 `HOI4D` 100% 右手）产生了背景捷径。
  - **处方**：在 VLM 打标模板中强制要求所有单手窗口补齐 `"while the left/right hand stays still"`，并降低 `0-bit` 手别熵数据源的采样权重。
- **现象 2：Arm B 的 `Aligned Point` 高，但 `Deictic "object A"` 很低（`< +15 mm`）**
  - **病因**：模型全靠文本里的物体名词偷懒，`<TGT>` 门控没有真正打开（或 `window_start > 0` 漏了坐标）。
  - **处方**：检查 `target_extractor.splice_gate` 是否 `> 0.28`，确保使用从头训 Canary（而非 `380k` 低 lr 热启动），并确认 `compile-jsonl --prompt-style 3state` 已开启 30% Deictic 遮名词训练。
- **现象 3：Arm B 很高，但 Arm A（`Pure Text`）很低（`< +15 mm`）**
  - **病因**：文本里的目标名词/空间方位词太模糊（如全写成了 `"the object"`），离开 `<TGT>` 坐标后语言本身指代不清。
  - **处方**：在文本中补齐 **1 个外观/类别名词 + 桌面方位词**（如 `"the blue mug on the left"`）。
- **现象 4：Axis-3 动词幅度小、`R1_lift`（上提）或 `R5_hold`（静止抑制）不通过**
  - **病因**：仍存在跨阶段长句贴多滑窗（把静止帧和上提帧混在同一句文本里）。
  - **处方**：检查 Stage-0 `idle_window_contradiction_pct` 是否 `<= 5%`、`early_vs_late_window_dir_cos` 是否 `>= +0.25`；确保 `stride=30` 分窗口重标并开启了 `consistent_text: false`（`train_sop_canary.sh --bundle` 已自动开启）。

---

## 附录：本次交付的 SOP 文件清单

1. **Stage-0 文本与侧车质量门禁**：`script/sop_preflight_text_audit.py`
   - 工作区 9 数据源实测报告：`/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/preflight_workspace_audit.md`
2. **Stage-0.5 VLM 窗口 3D 事实导出器 & 零拷贝自定义文本 Bundle 编译器**：`script/sop_build_custom_text_sidecar.py`
   - 导出样例：`/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/sample_window_3d_facts.jsonl`
3. **Stage-1 快速 Canary 实验配置与一键启动器**：
   - Arm A（纯文本解耦对照）：`conf/experiment/sop_canary_a_puretext_v3.yaml`
   - Arm B（3-State `<TGT>` 视觉+3D 提示主路线）：`conf/experiment/sop_canary_b_visprompt_3state_v3.yaml`
   - Arm C（回归+扩散双模保底验证）：`conf/experiment/sop_canary_c_dualmode_retention_v3.yaml`
   - 启动脚本（支持 `--arm a|b|c`、`--bundle DIR`、`--bundle-only`、`--dry-run`）：`train_sh/train_sop_canary.sh`
4. **Stage-2 四轴反事实 CPU 评测基准**：`script/sop_eval_text_effectiveness.py`
   - 4 代历史模型实测校准记分牌：`/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/calibration_scoreboard.md`
5. **SOP 工具链自动化单元测试**：`tests/sop/test_sop_toolkit.py`（CPU 实测 `7/7 OK`）
