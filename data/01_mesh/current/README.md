# 当前使用的 Action 4 模型

这里是后续脚本应优先使用的稳定入口。

完整生成方法、来源边界和答辩表述见：

`md记录文档/当前Action4工程Mesh生成方法详解.md`

模型：

`models/obj_000001.ply`

来源：

`data/01_mesh/candidates/action4_structured_reference/`

该模型已通过严格几何检查和 HCCEPose 小规模渲染。历史
`data/01_mesh/selected/mesh.obj` 仅保留作早期单图 TripoSR 对照，不应再用于
生成新的正式数据。

当前验收结果：

- 63,744 个顶点，127,484 个三角面；
- 1 个连通部件，封闭且法线绕序一致；
- 外接框尺寸为 `70.5 × 32.8 × 44.2 mm`；
- 严格检查没有发现问题；
- 已完成 8 帧 HCCEPose 彩色图、深度图、掩码和 BOP 位姿标注测试。

相关文件：

- `audit.json`：最终自动检查报告；
- `preview_axes.png`：正面、背面、右侧和顶部坐标方向预览；
- `data/02_synthetic/pilot_structured_action4_v2/`：最终渲染冒烟结果。
