# B9.1 Overnight Summary

- Finished (UTC): `2026-07-31T17:34:28.666825+00:00`
- Freeze soft-face v1 SHA256 unchanged: **True**
- DONE: DONE_S0.json, DONE_S1.json, DONE_S2.json, DONE_S5_static.json, DONE_S7_full.json, DONE_T2_raw_guard.json, DONE_T3_multiface.json, DONE_T4_causal.json, DONE_T5_offline.json

## Reliability calibration

- enabled=`True` auroc=`0.8695434367843738` n=`674` reason=`pass`

## Local gates

### T2_raw_guard

- pass_local: **True**
- `open_high_rel_move_down_50`: True
- `open_cross_vs_raw_3pct`: True
- `open_collapse_vs_raw_3pct`: True
- `button_A_step_norm_p95_down_20`: False
- `button_A_held_le_20`: True
- `button_A_collapse_le_v1`: True
- `button_B_step_norm_p95_down_20`: False
- `button_B_held_le_20`: True
- `button_B_collapse_le_v1`: True
- `end_lost_false_draw_0`: True
- `clear_cross_near_v1`: True

### T3_multiface

- pass_local: **True**
- `open_high_rel_move_down_50`: True
- `open_cross_vs_raw_3pct`: True
- `open_collapse_vs_raw_3pct`: True
- `button_A_step_norm_p95_down_20`: True
- `button_A_held_le_20`: True
- `button_A_collapse_le_v1`: True
- `button_B_step_norm_p95_down_20`: True
- `button_B_held_le_20`: True
- `button_B_collapse_le_v1`: True
- `end_lost_false_draw_0`: True
- `clear_cross_near_v1`: True

### T4_causal

- pass_local: **False**
- `open_high_rel_move_down_50`: False
- `open_cross_vs_raw_3pct`: True
- `open_collapse_vs_raw_3pct`: True
- `button_A_step_norm_p95_down_20`: True
- `button_A_held_le_20`: False
- `button_A_collapse_le_v1`: True
- `button_B_step_norm_p95_down_20`: True
- `button_B_held_le_20`: False
- `button_B_collapse_le_v1`: True
- `end_lost_false_draw_0`: True
- `clear_cross_near_v1`: True

### T5_offline

- pass_local: **False**
- `open_high_rel_move_down_50`: False
- `open_cross_vs_raw_3pct`: True
- `open_collapse_vs_raw_3pct`: True
- `button_A_step_norm_p95_down_20`: True
- `button_A_held_le_20`: False
- `button_A_collapse_le_v1`: True
- `button_B_step_norm_p95_down_20`: True
- `button_B_held_le_20`: False
- `button_B_collapse_le_v1`: True
- `end_lost_false_draw_0`: True
- `clear_cross_near_v1`: True

## Segment metrics

| method | bucket | cross | collapse | step_norm_p95 | high_rel_move | held | lost_false |
|---|---|---:|---:|---:|---:|---:|---:|
| T0_raw | open | 3.4802 | 0.1864 | 0.5138 | 0.0000 | 0.0000 | 0 |
| T0_raw | button_A | 4.4062 | 0.4062 | 0.5021 | 0.0000 | 0.0000 | 0 |
| T0_raw | button_B | 3.7800 | 0.2333 | 0.3476 | 0.0000 | 0.0000 | 0 |
| T0_raw | end | 3.9472 | 0.4824 | 0.3898 | 0.0000 | 0.0000 | 0 |
| T0_raw | clear_control | 3.7004 | 0.2110 | 0.2245 | 0.0000 | 0.0000 | 0 |
| T1_v1 | open | 2.6780 | 0.1130 | 0.5250 | 0.0000 | 0.0000 | 0 |
| T1_v1 | button_A | 3.4688 | 0.2723 | 0.5263 | 0.0000 | 0.0000 | 0 |
| T1_v1 | button_B | 2.7133 | 0.1200 | 0.3215 | 0.0000 | 0.0000 | 0 |
| T1_v1 | end | 2.9331 | 0.2430 | 0.3659 | 0.0000 | 0.0000 | 0 |
| T1_v1 | clear_control | 2.3418 | 0.0802 | 0.1747 | 0.0000 | 0.0000 | 0 |
| T2_raw_guard | open | 2.2542 | 0.0508 | 0.3675 | 0.0000 | 0.0000 | 0 |
| T2_raw_guard | button_A | 2.5402 | 0.1116 | 0.4416 | 0.0000 | 0.0000 | 0 |
| T2_raw_guard | button_B | 2.3000 | 0.0200 | 0.2587 | 0.0000 | 0.0000 | 0 |
| T2_raw_guard | end | 2.6056 | 0.1373 | 0.2393 | 0.0000 | 0.0000 | 0 |
| T2_raw_guard | clear_control | 2.1646 | 0.0253 | 0.1702 | 0.0000 | 0.0000 | 0 |
| T3_multiface | open | 2.2147 | 0.0565 | 0.2939 | 0.0000 | 0.0000 | 0 |
| T3_multiface | button_A | 2.4286 | 0.0670 | 0.3574 | 0.0000 | 0.0000 | 0 |
| T3_multiface | button_B | 2.2400 | 0.0200 | 0.2042 | 0.0000 | 0.0000 | 0 |
| T3_multiface | end | 2.5211 | 0.1056 | 0.2384 | 0.0000 | 0.0000 | 0 |
| T3_multiface | clear_control | 2.1561 | 0.0338 | 0.1658 | 0.0042 | 0.0000 | 0 |
| T4_causal | open | 2.0255 | 0.0064 | 0.1250 | 0.0621 | 0.1243 | 0 |
| T4_causal | button_A | 2.4037 | 0.0642 | 0.2073 | 0.1607 | 0.2545 | 0 |
| T4_causal | button_B | 2.1475 | 0.0164 | 0.1897 | 0.1000 | 0.2400 | 0 |
| T4_causal | end | 2.3644 | 0.0890 | 0.1796 | 0.1373 | 0.2711 | 0 |
| T4_causal | clear_control | 2.1181 | 0.0422 | 0.1454 | 0.0549 | 0.1013 | 0 |
| T5_offline | open | 2.0255 | 0.0064 | 0.1250 | 0.0621 | 0.1243 | 0 |
| T5_offline | button_A | 2.4037 | 0.0642 | 0.2073 | 0.1607 | 0.2545 | 0 |
| T5_offline | button_B | 2.1475 | 0.0164 | 0.1897 | 0.1000 | 0.2400 | 0 |
| T5_offline | end | 2.3644 | 0.0890 | 0.1796 | 0.1373 | 0.2711 | 0 |
| T5_offline | clear_control | 2.1181 | 0.0422 | 0.1454 | 0.0549 | 0.1013 | 0 |

## Full video (FINAL_CAUSAL)

- temporal_structure: `t3`
- cross=2.308139534883721 collapse=0.07776162790697674
- step_norm_p95=0.2930834846764876 held_rate=0.0 lost_false_draw=0
- vs freeze v1: cross 2.9280523255813953→2.308139534883721, collapse 0.23074127906976744→0.07776162790697674
- full regression gate vs v1 freeze: **PASS**

## Promotion decision

- Outer delivery NOT modified by this overnight run.
- Freeze `STAGE-B9_softface_v1_frozen` must remain intact.
- Promote only if local gates + full gate + human contact-sheet review all pass.

## Artifacts

- Root: `data/05_test/stages/STAGE-B9_1_temporal_trial`
- Contact sheets: `T*/CONTACT.jpg`, `VIEW_B9_1_baseline_contact_sheet.jpg`
- Full: `FINAL_CAUSAL.mp4`
- Plan: `md记录文档/规划/0801_B9.1局部错点与遮挡时序过夜攻坚.md`
- Diary: `md记录文档/日记/0801.md`（§十三 B9.1 过夜）


## T3.1 follow-up (0801 morning)

{
  "T3": {
    "cross_per_inst": 2.308139534883721,
    "collapse_per_inst": 0.07776162790697674,
    "step_norm_p95": 0.2930834846764876,
    "meshes_drawn": 2752,
    "soft_face_skip_ok": 0
  },
  "T3.1": {
    "cross_per_inst": 2.2289879931389365,
    "collapse_per_inst": 0.08576329331046312,
    "step_norm_p95": 0.23417698838923817,
    "meshes_drawn": 2332,
    "soft_face_skip_ok": 383
  }
}

promote_trial_best=False
See `T3_1_bg_gate/`.
