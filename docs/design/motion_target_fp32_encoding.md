# Motion target FP32 编码

状态：已实现
最后更新：2026-08-20

## 问题

Lightning 的 `16-mixed` precision 会给整个 training/validation step 加上
autocast，其中包含 `MANOEnDecoder.encode` 的 GT motion target 构造。

`cam0_prev_local_delta` 的相邻旋转为：

    delta_R[t] = R_c0[t-1]^T R_c0[t]

相邻帧通常非常接近，因此 `delta_R` 接近 identity。FP16 矩阵乘法和旋转转换
产生的量化误差随后会除以很小的 motion std，从而在 normalized simple loss 中
被放大。

HOT3D epoch29 的全量诊断结果：

- FP32 target encoding：simple loss 0.34737
- ambient FP16 target encoding：simple loss 0.60601
- 原双卡 TensorBoard：simple loss 0.60784
- `delta_global_orient_prev_r6d` 的 loss 贡献从 0.03629 增至 0.29487

## 精度边界

`MANOEnDecoder.encode` 始终关闭 ambient autocast，使用数据 batch 原有的 FP32
MANO 参数、外参和 FP32 normalization statistics 构造 target。

以下部分不变：

- 模型 forward/backward 继续使用 `16-mixed`
- experiment 中的 `runtime.precision` 不变
- prediction decode、几何 loss 和 consistency loss 的既有精度策略不变
- motion representation、字段顺序、stats 文件与 checkpoint shape 不变

该边界位于 endecoder 内部，因此训练、验证、统计脚本以及未来调用者不会因外层
autocast scope 不同而得到不同 target。

## 兼容性

代码与已有 checkpoint 的 tensor shape 兼容，但 target 数值语义被纠正。旧
checkpoint 是在受 FP16 污染的 target 上训练得到的；公平实验应从共同的原始
初始化重新训练，不建议把旧 run 直接续训后与新 run 比较。

## 性能

只有 target 侧的小型旋转矩阵运算和归一化使用 FP32。主干网络仍为混合精度，
因此预期训练吞吐和显存变化很小。

## 验收标准

- 外层未开启 autocast 与开启 autocast 时，`MANOEnDecoder.encode` 输出逐元素一致
- target 输出保持 FP32
- prev-local representation 的 rollout、mask 和 consistency 单元测试继续通过
- experiment 仍配置为 `16-mixed`

## 实现位置

- `model/mano_endecoder.py`：`MANOEnDecoder.encode`
- `script/cam0_prev_local_delta_unittest.py`

## 变更记录

- 2026-08-20：禁止 motion target encoding 继承 Lightning ambient autocast，并新增精度回归测试。
