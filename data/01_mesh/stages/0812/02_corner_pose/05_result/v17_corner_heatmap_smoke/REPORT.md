# G3/G4 角点 Heatmap 尖峰监督门禁报告

> None · SYNTH_ONLY · 解码 `window_hard_then_soft`

## 门禁

| 指标 | 值 | 阈值 | 结果 |
|---|---:|---:|---|
| PCK@0.05（固定编号，门禁项） | 0.250 | ≥0.9 | FAIL |
| PCK@0.05（对称感知，仅诊断） | 0.250 | ≥0.9 | FAIL |
| 需要重标的样本比例 | 0.400 | — | — |
| concentration 中位 | 0.049 | ≥0.8 | FAIL |
| 负样本误报 | 0.0 | ≤0.05 | PASS |
| conf_min 建议 | 0.468 | — | — |
| vis AUC | 0.7828571428571428 | ≥0.9 参考 | — |
| mean/median px | 53.365227138996126 / 39.88906288146973 | — | — |
| best epoch | 20 | — | — |

**总门禁：FAIL**

## 训练要点（相对 P5v1）

- `coord_weight=2.0` + 窗口 soft（r=6），禁止全局 soft 均值损失
- concentration 惩罚目标 0.8
- 可见性头 + 显式 objectness 头 + 负样本热力图压零
- 对称感知损失：关（长方体 D2 群 4 种等价编号取最优）
- 选模：`PCK@0.05(对称感知) + 0.15×concentration_median`

## 产物

- `02_corner_pose/05_result/v17_corner_heatmap_smoke/best.pt`
- `02_corner_pose/05_result/v17_corner_heatmap_smoke/training_curves.png`

## 下一步

- PASS → G5 真实视频（YOLO∪腕带 → crop → G3 → PnP）
- FAIL → 查 curves；conc 低则加大 conc_weight / 加数据；PCK 低则扩渲
