# 00 — 历史参考：刚体标准长方体（PnP 投影框）

办法：检测/角点 → `solvePnP` 对齐 **固定尺寸 AABB 长方体** → `projectPoints` 画 8 角立体框。

- **总览入口：** [`README.md`](README.md)
- **复现：** [`RUN.md`](RUN.md)
- **主脚本：** `code/run_video_rigid_box.py`
- **主规划：** `docs/01_规划_0730稳定立体八角框攻坚.md`
- **完整 stage：** `STAGE-B5_rigid_audit/`

## 主视频

| 文件 | 说明 |
|------|------|
| `VIEW_B5_rigid_box.mp4` | 标准刚体长方体投影 |
| `VIEW_B5_rigid_gate.mp4` | 刚体 + 门控 |
| `VIEW_B5_rigid_gate_pad1.20.mp4` | pad1.20 消融优选 |
| `VIEW_B8_demo_rigid_gate_hardft_full.mp4` | B8 演示刚体门控 |
| `VIEW_B5_raw_corners.mp4` | 对照：raw 八点连线 |

角色：观感参考；**不是** SYNTH-ONLY 合规 best，也不能代替 2D 角点验收尺子。
