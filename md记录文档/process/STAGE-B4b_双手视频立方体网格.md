# 0729 STAGE-B4b · 双手视频立方体网格叠加（时序初探）

**标识：** `STAGE-B4b`  
**状态：** 完成（可视化推进；非最终位姿产品）  
**日期：** 2026-07-30

## 要不要做「连续视频动态」？

**现在值得做，但定位是检验/观感，不是下一主杠杆。**

| 做法 | 现在做吗 | 理由 |
|------|----------|------|
| 视频上画 **BB8 立方体网格** | **要** | 只打点看不出姿态是否「像盒子」；网格一眼暴露 ID 错/抖 |
| 轻量 **EMA 平滑** | **可试** | 减闪烁，方便看连续感；治不好错 ID |
| 完整门控 / Kalman / 丢检重挂 | 可后置 | 角点难帧 + 无标定 `K` 时收益有限 |

结论：B4b 先把「连续画面 + 立方体线框」跑通；主提升仍靠 **难帧补标再训** 与 **B2 标定**。

## `python` 报错修正

系统没有裸 `python`。完整说明见：`Python环境与视频播放.md`

```bash
source scripts/activate_hccepose.sh
# 或
/home/shennanfeng/miniconda3/envs/hccepose/bin/python scripts/05_test/manual_label_corners.py \
  --crops data/05_test/real_corner_hard_todo_crops \
  --list data/05_test/real_corner_hard_todo_top32.txt \
  --output data/05_test/real_corner_labels.json
```

## 视频播不了？

旧文件是 `mp4v`，Cursor 预览会报错。已换成 **H.264**：直接打开  
`data/05_test/b4b_dualhand_cube_overlay.mp4`  
或 `data/05_test/b4b_dualhand_cube_overlay.mp4`（外层唯一；已是 H.264）。

## 立方体视频产物

脚本：`scripts/05_test/run_video_cube_overlay.py`

- 检测 B1c → crop → 角点 B3b → 把 8 点映射回全图  
- 按 BB8 `EDGES` 画 **线框 + 角点编号**  
- 左右手按 box 中心 x 分轨，做角点 **EMA**  
- reproj 过门控（默认 45px）则只留灰点，避免乱网格

```bash
/home/shennanfeng/miniconda3/envs/hccepose/bin/python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt \
  --corners-3d data/02_synthetic/train_structured_action4_v5_dual/models/bbox_corners_mm.json \
  --output data/05_test/b4b_dualhand_cube_overlay.mp4 \
  --stride 2 --max-frames 240 --start-frame 400 --ema 0.55
```

试跑摘要（240 处理帧）：

| 项 | 值 |
|----|----|
| 有检测帧 | 238/240 |
| 画出网格次数 | 403 |
| 高 reproj 门控 | 62 |
| reproj median | ~30 px |
| 输出（唯一可播） | `data/05_test/b4b_dualhand_cube_overlay.mp4` |
| 静帧 | `data/05_test/VIEW_B4b_cube_stills.jpg` |

## 观看时注意

- 网格来自**网络预测角点连线**（诚实），不是「完美 CAD 投影」。  
- 绝对平移仍用占位 crop `K`，毫米位姿不可信。  
- 若网格扭成非长方体 / 角标乱跳 → 仍是 ID/难帧问题，回去标 `hard_todo_top32`。

## 下一刀（不变）

1. 用上面修正命令标难帧 32 张 → 再训  
2. B2 标定后，可用「PnP 投影网格」替换/对照预测连线  
3. 再加重门控与轨迹平滑  
