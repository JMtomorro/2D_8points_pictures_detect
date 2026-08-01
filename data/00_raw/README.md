# 00_raw — 原始输入

| 子目录 | 内容 |
|--------|------|
| `photos_handheld/` | Action 4 手持多视角照片，通常有手部遮挡，曾用于早期 TripoSR 试验。 |
| `photos_product/` | 干净产品图；其中 `view_04.jpg` 用于生成当前历史候选模型。 |
| `photos_reconstruction/` | 正式重建照片存放位置，需要同一设备、无遮挡且视角连续，详见目录内说明。 |
| `camera_calibration/` | 拍摄目标视频的 `head_left` 相机内参与标定说明。 |
| `test_video/` | 考核目标视频 `head_left_rgb_raw.mp4`。 |

## 当前输入质量结论

- `photos_product/`：包含干净产品图，但并非同一设备、同一拍摄条件下的连续多视角数据。
- `photos_handheld/`：包含 23 个视角，但单张仅约 15～25 万像素，而且手部遮挡严重。
- `photos_reconstruction/`：仍需补充；这是完成高质量第一步最关键的用户输入。
- 现有数据可以跑通流程，但不足以生成用于最终训练的可靠模型。
