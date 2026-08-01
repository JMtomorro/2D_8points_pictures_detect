# 训练权重最新用法（0731 · 2D 角点主线）

```bash
source scripts/activate_hccepose.sh

# 候选展示：双手视频 2D 八角点线框（B8 难帧可见角微调）
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_hard_pad120/best.pt \
  --corner-decoder local_softargmax \
  --crop-padding 1.20 \
  --draw-mode corners \
  --output data/05_test/VIEW_B8_corners_2d_hardft_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 --ema 0
```

正式原始识别视频使用 `--ema 0`；`--ema 0.55` 只能作为平滑展示版。  
基线权重：`corner_heatmap_v2_resnet_b3b_geo/best.pt`。B8 是否正式替换 B3b，
等待独立测试集确认。  
指标：`data/05_test/COMPARE_B8_b3b_vs_hardfinetune.json`。
