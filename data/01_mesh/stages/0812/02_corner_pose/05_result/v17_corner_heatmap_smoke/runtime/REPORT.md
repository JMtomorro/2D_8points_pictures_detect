# G3/G4 角点 Heatmap 尖峰监督门禁报告

> NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition · SYNTH_ONLY · 解码 `window_hard_then_soft`

## 门禁

| 指标 | 值 | 阈值 | 结果 |
|---|---:|---:|---|
| PCK@0.05（固定编号，门禁项） | 0.828 | ≥0.9 | FAIL |
| PCK@0.05（对称感知，仅诊断） | 0.828 | ≥0.9 | FAIL |
| 需要重标的样本比例 | 0.022 | — | — |
| concentration 中位 | 0.964 | ≥0.8 | PASS |
| 负样本误报 | 0.05 | ≤0.05 | PASS |
| conf_min 建议 | 0.300 | — | — |
| vis AUC | 0.9095967797077474 | ≥0.9 参考 | — |
| mean/median px | 13.635066867149952 / 5.763851642608643 | — | — |
| best epoch | 47 | — | — |

**总门禁：FAIL**

## 训练要点（相对 P5v1）

- `coord_weight=2.0` + 窗口 soft（r=6），禁止全局 soft 均值损失
- concentration 惩罚目标 0.8
- 可见性头 + 显式 objectness 头 + 负样本热力图压零
- 对称感知损失：关（长方体 D2 群 4 种等价编号取最优）
- 选模：`PCK@0.05(对称感知) + 0.15×concentration_median`

## 产物

- `/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812/02_corner_pose/08_result_v18_fixed_id_6000/best.pt`
- `/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812/02_corner_pose/08_result_v18_fixed_id_6000/training_curves.png`

## 下一步

- PASS → G5 真实视频（YOLO∪腕带 → crop → G3 → PnP）
- FAIL → 查 curves；conc 低则加大 conc_weight / 加数据；PCK 低则扩渲
