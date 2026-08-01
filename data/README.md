# data/ · 数据层总览（0730 整理约定）

各子目录统一规则：

1. **外层** = 当前主用结果 / 仍被训练引用的数据 / `README.md` + `DOC_最新用法.md`
2. **`stages/`** = 旧阶段归档（可查、默认可不看）
3. 新产出先放外层；被替代后再挪进对应 stage

| 目录 | 外层主用 |
|------|----------|
| `01_mesh/` | `current/` |
| `02_synthetic/` | `v5_dual` +（仍引用的）`v4_dual_pilot` |
| `03_network/` | `yolo_b1c_mix` + `real_corner_mix_v1` + v4v5/v5 corners |
| `04_train/` | B1c 检测 + B3b/B3/v5mix 角点权重 |
| `05_test/` | `result/{video,picture,metrics}` 当前交付；`labels/` 标注；`stages/` 历史 |


测试与可视化细节见 `05_test/README.md`。
