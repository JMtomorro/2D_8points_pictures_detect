# V16 pose crop bridge

V16 不重新训练 YOLO，也不把支架框改称 Action4 检测框。它在冻结的 V13+V15 候选之后生成供角点网络使用的稳定方形 crop：合并同腕嵌套候选、保留完整机身与安装座上下文，再只对 crop 做 EMA。

## 结论

- 用户指出的首帧右腕支架误框已修正：`frame000.jpg` 中 crop 覆盖完整 Action4；
- 冻结 4 帧/8 实例：crop 对 GT 的覆盖率为 8/8，最小覆盖率 1.0；
- 95.1 秒全视频：连续帧 IoU 均值从 V15 的 0.7408 提升到 0.8545；
- 连续帧 IoU≥0.3 比例从 0.8772 提升到 0.9559；
- 检出帧率与双目标帧率不变，因此没有用放宽检测条件换取稳定性。

这里输出的是 **pose-network crop**，不是更紧的目标检测框。若后续角点网络失败，可关闭 V16，V13+V15 原路径不受影响。

## 快速查看

- 全视频：`result/03_real_eval/v16_full_pose_crops/annotated.mp4`
- 首帧：`result/03_real_eval/v16_full_pose_crops/frame000.jpg`
- 全视频统计：`result/03_real_eval/v16_full_pose_crops/full_video_stability.json`
- 稀疏覆盖审计：`result/03_real_eval/v16_smoke_pose_crops/crop_coverage.json`

核心入口：`03_inference/build_pose_crops.py`；固定参数：`00_config/v16_config.json`。
