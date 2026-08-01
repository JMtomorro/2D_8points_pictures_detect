# 当前该看什么（result 入口）

> 更新：2026-08-01 · S9.0 H1 过闸；**S9 schema 已签，objectness/amodal 开工**

## 视频 `video/`

| 文件 | 角色 |
|------|------|
| `VIEW_B9_1_T3.4_H1_full.mp4` | **B9.1 当前试验交付**（t3.4 + det-gate + ref + **family-hysteresis h1**） |
| `VIEW_B9_1_T3.4_ref_full.mp4` | T3.4 对照（无 family 迟滞） |
| `VIEW_B9_B8.12a_softface_v14_all8_ema0_full.mp4` | **soft-face v1.4 交付**（无 temporal） |
| `VIEW_B9_B8.12a_softface_all8_ema0_full.mp4` | soft-face 同内容别名 |
| `VIEW_B8_B8.12a_all8_ema0_full.mp4` | B8 hard 对照 |
| `VIEW_B9_1_T3.3_det_gate_full.mp4` | T3.3 对照 |

冻结：`../stages/STAGE-B9_1_T3.4_H1_frozen/`、`STAGE-B9_1_T3.4_ref_frozen/`、`STAGE-B9_softface_v1.4_frozen/`

## 图片 `picture/`

- `CONTACT_S9_0_T34_vs_H1.jpg` — S9.0 接触表
- `VIEW_BB8_cheat_sheet.jpg` / `VIEW_BB8_real_id_panel.jpg` — 编号参考

## 指标 `metrics/`

- `COMPARE_S9_0.json` / `VIEW_B9_1_T3.4_H1_full.json`

## 标注

见 `../labels/`。S9.1 schema 人工草案：`data/03_network/action4_bb8_schema_v1_HUMAN.md`（待签字）
