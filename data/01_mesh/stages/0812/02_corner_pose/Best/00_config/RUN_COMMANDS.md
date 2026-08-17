# V51 训练与原始观察复现

在 `/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812` 目录执行。

最终超保守后训练的核心参数为：三帧 `causal`、crop 对齐、20% V51 + 80% V18 replay、每轮 12,000 次样本曝光、head LR `5e-7`、backbone LR `5e-8`、两轮。输入初始化为 `84_result_v51_data_scaling/pretrain_0250_e8/best.pt`。

真实视频完整观察：

```bash
CUDA_VISIBLE_DEVICES=1 /home/sjm/miniconda3/envs/mvpainter/bin/python \
  03_real_video_eval/01_inference/run_v19_video_corners.py \
  --weights 02_corner_pose/Best/04_model/v51_corner_observation.pt \
  --output /tmp/v51_raw_observer --max-frames 2853 --device cuda:0
```

训练不得把真实视频、真实角点或真实伪标签加入 manifest。
