# 0813 关键复现命令

所有训练均只读取合成数据。真实视频只用于最终推理与冻结稀疏评估。

## 环境

- Python：`/home/sjm/miniconda3/envs/mvpainter/bin/python`
- Blender：`/home/sjm/桌面/3D_rebuild/开源代码/hunyuan_workspace/tools/blender/blender`
- 预训练权重：`/home/sjm/桌面/3D_rebuild/3D-VISION_project/yolo11s.pt`
- 本轮实际使用：物理 GPU 2 或 3；V5/V6 使用当时空闲的物理 GPU 3。
- 沙箱内可能出现 `torch.cuda.is_available() == False`；GPU 命令需要在允许访问设备的外部执行环境运行。

## V5 正式渲染

```bash
BLENDER -b MASTER_BLEND --python 01_data_generation/render_pose_hardnegative_v5.py -- \
  --output 08_dataset_v5 --count 240 --train-count 200 --seed 81350
```

## V5/V6 数据集

```bash
PYTHON 01_data_generation/build_v3_dataset.py --root 08_dataset_v5 --seed 81350
PYTHON 01_data_generation/build_v6_strong_sensor_dataset.py \
  --source-root 08_dataset_v5 --output 09_dataset_v6_strong_sensor --seed 81360
```

## 训练

```bash
CUDA_VISIBLE_DEVICES=3 PYTHON 02_training/train_smoke_v3.py \
  --data DATASET_YAML --weights YOLO11S --output result/02_training \
  --name RUN_NAME --epochs 100 --imgsz 640 --batch 32 --device 0
```

## 冻结真实视频推理与评估

```bash
CUDA_VISIBLE_DEVICES=3 PYTHON 03_inference/infer_video.py \
  --weights BEST_PT --video test_raw_smoke_15s.mp4 --output OUTPUT \
  --conf 0.01 --imgsz 640 --device 0

PYTHON 04_analysis/evaluate_sparse_real_gt.py \
  --gt gt_boxes.json --predictions OUTPUT/frame_predictions.json \
  --output OUTPUT/sparse_gt_metrics.json --frames-dir result/03_real_eval/frames --iou 0.3
```

路径占位符应替换为本阶段目录中的实际绝对路径。完整参数也保存在各训练目录的 `args.yaml`。
