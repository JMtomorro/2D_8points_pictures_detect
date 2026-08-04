# S10 真序列标注（gap 2–5）

已挖到 **20** 段候选（见 `amodal_todo_s10_true_seq.json`）。

## 导出 crops

```bash
source scripts/activate_hccepose.sh
python scripts/05_test/prepare_amodal_batch1.py \
  --todo data/05_test/labels/s10_true_sequence/amodal_todo_s10_true_seq.json \
  --output data/05_test/labels/s10_true_sequence/crops
```

## 标注（满 8 点 amodal + 真实 vis/sup）

```bash
python scripts/05_test/label_amodal_crops.py \
  --crops data/05_test/labels/s10_true_sequence/crops \
  --list  data/05_test/labels/s10_true_sequence/crops/todo_batch1.txt \
  --meta  data/05_test/labels/s10_true_sequence/crops/meta_batch1.json \
  --output data/05_test/labels/s10_true_sequence/amodal_s10_true_seq_labels.json \
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

整段 sequence 只进 train 或只进 val，禁止拆帧。
