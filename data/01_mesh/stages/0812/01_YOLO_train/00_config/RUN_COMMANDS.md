# 运行命令摘要

下面的`<ROOT>`指本阶段目录，`<BLEND>`指`../00_model_prepare/08_context_assets_v2/01_models/action4_wrist_context_master.blend`的绝对路径。训练前运行`select_gpu.py`，再把选出的物理编号写入`CUDA_VISIBLE_DEVICES`。

```bash
# 第一轮三维源场景
blender -b <BLEND> --python <ROOT>/01_data_generation/render_smoke_dataset.py -- \
  --output <ROOT>/05_dataset_smoke --count 60 --train-count 48 --seed 812

# 第一轮数据派生
python <ROOT>/01_data_generation/build_dataset_variants.py \
  --root <ROOT>/05_dataset_smoke --seed 812

# 第二轮宽姿态与负样本
blender -b <BLEND> --python <ROOT>/01_data_generation/render_smoke_dataset.py -- \
  --output <ROOT>/05_dataset_smoke_round2 --count 30 --train-count 24 \
  --seed 814 --pose-mode wide --negative-probability 0.20 --start-index 60

# 合并第二轮数据
cd <ROOT>/01_data_generation
python build_round2_dataset.py --round1 <ROOT>/05_dataset_smoke \
  --round2 <ROOT>/05_dataset_smoke_round2 \
  --output <ROOT>/05_dataset_smoke_combined --seed 814

# 推荐继续实验的训练入口
CUDA_VISIBLE_DEVICES=<PHYSICAL_GPU> python <ROOT>/02_training/train_smoke.py \
  --data <ROOT>/05_dataset_smoke_combined/dataset.yaml \
  --weights /home/sjm/桌面/3D_rebuild/3D-VISION_project/yolo11n.pt \
  --output <ROOT>/result/02_training --name improved_wide_hardneg_60e \
  --epochs 60 --imgsz 512 --device 0

# 真实视频推理
CUDA_VISIBLE_DEVICES=<PHYSICAL_GPU> python <ROOT>/03_inference/infer_video.py \
  --weights <ROOT>/result/02_training/improved_wide_hardneg_60e/weights/best.pt \
  --video /home/sjm/桌面/3D_rebuild/3D-VISION_project/data/00_raw/test_raw_smoke_15s.mp4 \
  --output <ROOT>/result/07_real_wide_hardneg --conf 0.10 --imgsz 640 --device 0
```

