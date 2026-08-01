# data/05_test · 测试与可视化

> 约定（0801）：**功能代码**在 `scripts/05_test/`；**过程记录**在 `md记录文档/`；**本目录只放数据/结果**。  
> 结果按类型进 `result/`；标注进 `labels/`；历史进 `stages/`；缓存进 `_runtime/`。

## 先看哪里

| 路径 | 内容 |
|------|------|
| [`result/CURRENT.md`](result/CURRENT.md) | **当前该看的视频/图/指标** |
| [`result/video/`](result/video/) | 可播交付与对照视频 |
| [`result/picture/`](result/picture/) | 接触表、编号 cheat sheet |
| [`result/metrics/`](result/metrics/) | COMPARE / 冻结 JSON |
| [`labels/`](labels/) | 真实角点标注与 crop |
| [`DOC_最新用法.md`](DOC_最新用法.md) | 怎么跑 |
| `stages/` | 历史阶段与冻结备份 |
| `_runtime/` | 运行缓存（可忽略） |

## 外层软链接（兼容旧路径）

根目录仍保留少量同名软链，指向 `result/` 或 `labels/`，旧脚本/日记路径可继续用。  
**请优先用 `result/` 与 `labels/` 真实路径**；新产出请直接写到对应子目录。

当前交付快捷入口：

- `VIEW_B9_1_T3.4_ref_full.mp4` → `result/video/`（B9.1 试验）
- `VIEW_B9_B8.12a_softface_*_full.mp4` → `result/video/`（soft-face 交付）
- `VIEW_B8_B8.12a_all8_ema0_full.mp4` → `result/video/`（B8 对照）
- `VIEW_BB8_*.jpg` → `result/picture/`
- `real_corner_*` → `labels/`

## 权重（不在本目录）

- 检测：`data/04_train/yolo_action4_b1c_mix/weights/best.pt`
- 角点：`data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt`
- 解码：`local_softargmax` · padding：`1.20` · 展示：`EMA=0` + `vis-draw-mode=all`

## 归档说明

- 冻结实验：`stages/STAGE-B9_*_frozen/`、`STAGE-B9_1_*_frozen/`
- 0801 外层清理：`stages/STAGE-outer_cleanup_0801/`（旧片段视频与中间 COMPARE）
