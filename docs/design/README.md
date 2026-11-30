# Feature 设计文档

这里维护会改变模型行为、数据语义、loss、推理路径或训练协议的 feature 设计。

## 维护约定

每次新增或修改 feature 时，同步新增或更新一份设计文档。文档至少包含：

- 动机与问题
- 适用范围和不适用范围
- 数据或坐标约定
- 核心算法与公式
- mask 和异常数据行为
- 梯度流及 detach 边界
- 向后兼容策略
- 验收标准与测试
- 变更记录

实现和文档应在同一次修改中保持一致；如果代码行为与文档冲突，以修正二者的一致性为完成条件。

## 索引

- [Prev-local 相邻帧一致性监督](prev_local_adjacent_consistency.md)
- [Motion target FP32 编码](motion_target_fp32_encoding.md)
- [Full-image PRoPE 与 HOT3D raw PNG 缓存交接](full_image_prope_hot3d_cache.md)
- [Sliding10 文本坐标 sidecar](sliding10_coordinate_sidecar_plan.md)
