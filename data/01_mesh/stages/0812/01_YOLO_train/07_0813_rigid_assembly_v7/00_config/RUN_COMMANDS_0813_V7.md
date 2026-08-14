# V7 关键复现命令

以下命令中的项目路径保持原始绝对路径，训练时物理 GPU 通过 `CUDA_VISIBLE_DEVICES` 选择，脚本内部仍使用逻辑设备 `0`。

## 渲染 240 个独立源场景

```bash
blender -b action4_wrist_context_master.blend \
  -P 01_data_generation/render_rigid_assembly_v7.py -- \
  --output 05_dataset_v7_240 --count 240 --train-count 200 --seed 81472
```

## 构建训练集

```bash
python 01_data_generation/build_v7_dataset.py \
  --root 05_dataset_v7_240 --seed 81473
```

## 训练

```bash
CUDA_VISIBLE_DEVICES=3 python 02_training/train_yolo.py \
  --data 05_dataset_v7_240/dataset/dataset.yaml \
  --weights yolo11s.pt --output result/02_training \
  --name v7_rigid_yolo11s_100e --epochs 100 --imgsz 640 --batch 32 --device 0
```

## 冻结真实烟测

```bash
CUDA_VISIBLE_DEVICES=3 python 03_inference/infer_video.py \
  --weights result/02_training/v7_rigid_yolo11s_100e/weights/best.pt \
  --video test_raw_smoke_15s.mp4 --output result/03_real_eval/v7_conf001 \
  --conf 0.01 --imgsz 640 --device 0
```

## V6 标签完整性复核

```bash
python 04_analysis/audit_manifest_labels.py \
  --source-root 08_dataset_v5 \
  --derivative-labels 09_dataset_v6_strong_sensor/dataset/labels \
  --output result/00_label_audit/v6_manifest_label_audit.json
```
