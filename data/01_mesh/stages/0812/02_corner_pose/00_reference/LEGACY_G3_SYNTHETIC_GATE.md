# G3/G4 门禁报告 — **PASS（v3）**

> 2026-08-08 · SYNTH_ONLY · `--sym-loss` · `--hm-loss spatial_ce` · σ=1.5  
> 数据：`g2_corner_crops_v3`（遮挡标注）· 权重：`corner_heatmap_g3_v3/best.pt`（epoch **7**）

## 门禁

| 指标 | 值 | 阈值 | 结果 |
|---|---:|---:|---|
| PCK@0.05（对称感知） | **0.960** | ≥0.9 | **PASS** |
| concentration 中位 | **0.984** | ≥0.8 | **PASS** |
| 负样本误报 | **0.044** | ≤0.05 | **PASS** |
| conf_min 建议 | 0.977 | — | — |
| PCK@0.05（固定编号，仅报告） | 0.483 | — | — |
| sym mean/median px | 5.3 / **2.3** | — | — |
| vis AUC | 0.760 | ≥0.9 参考 | — |

**总门禁：PASS**

## 演进对照

| 版本 | pck_sym | conc | neg_fp | 备注 |
|---|---:|---:|---:|---|
| v1 黑块 | 0.202* | 0.148 | 0.08 | *固定编号；ID 不可解 |
| v2 纹理+sym | 0.852 | 0.922 | 0.054 | 主因已破，贴门 |
| v2c spatial_ce | 0.858 | 0.979 | 0.048 | conc/neg 过；手臂子集拖后腿 |
| **v3 遮挡标注** | **0.960** | **0.984** | **0.044** | **过门** |

关键一刀：无手臂子集在 v2c 上已是 0.936；`corner_valid` 补上臂遮挡后整体过线。

## 诊断（v3）

- `err_best` 中位 **2.4** px；`pck_if_id_free` **0.940**
- `id_swap_rate` 仍 ~0.50（D2 剩余对称；对称感知门禁已覆盖）

## 产物

- `data/04_train/corner_heatmap_g3_v3/{best.pt,summary.json,history.json,training_curves.png}`
- 数据：`data/03_network/g2_corner_crops_v3/`（6094 crops）
- 诊断：`diagnosis.json` / `qa_diag/`

## 下一步

**G5** 真实视频：YOLO∪腕带 → 256 crop → G3 v3 → PnP（对称感知）→ 长方体
