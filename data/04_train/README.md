# data/04_train · 训练权重

> 约定（0731 整理）：外层只留**当前合规基线与候选权重**；旧实验 / GLB 研究 / 过夜消融入 `stages/`。

## 外层先看（双手视频 · 2D 角点主线）

| 路径 | 说明 |
|------|------|
| `yolo_action4_b1c_mix/weights/best.pt` | **检测主用（B1c）** |
| `corner_heatmap_v3_b8_hard_pad120/best.pt` | **角点候选（B8 困难帧可见角微调）** |
| `corner_heatmap_v2_resnet_b3b_geo/best.pt` | **角点基线（B3b）** |
| `corner_heatmap_v2_resnet_b3_real/best.pt` | 角点易帧备选 |
| `corner_heatmap_v2_resnet_v5mix/best.pt` | A6 合成基线 / 微调 init |
| `DOC_最新用法.md` | 推理怎么指权重（主交付=2D 线框） |

## 归档 `stages/`

| 目录 | 内容 |
|------|------|
| `STAGE-B6_bb8_v3_overnight/` | 0731 BB8-v3 过夜消融权重（含 current 保守微调）；均未替换 B3b |
| `STAGE-GLB_research/` | GLB-B3style / GLB-v2 预训练（Hunyuan 许可受限，非正式交付） |
| `STAGE-A_mesh_ab_v1/` | GLB vs current 同配方小 CNN 对照权重 |
| `STAGE-early_pilots/` | pilot CNN |
| `STAGE-A_corners/` | A0～A4 系列权重 |
| `STAGE-A_ref/` | 参考热图实验 |
| `STAGE-B_detect/` | YOLO dual / B1b |
| `STAGE-B3_B3c/` | B3c 实验 |
| `_logs/` | `*_train.log` |

过夜负结果说明见 `md记录文档/规划/0730晚上过夜训练.md`。

> 0731 独立复核：B8 改善 final/困难定位，但 real_val 退化，困难 holdout 的
> non-id 仍为 75%。在独立测试集完成前，不直接宣布 B8 已正式替换 B3b。
