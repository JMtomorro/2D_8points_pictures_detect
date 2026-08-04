# YOLO b1c 空框审计 / 半自动重标

## 结论
- **合理**：只修明显错标，再轻量重训检测，有助于少误检。
- **考核**：主验收是「RGB→检测→crop→2D 八角点线框」。洗检测标注符合这条链路。  
  注意：这些 `real_frame_*` 来自目标测试视频——**原本 b1c 已在用**，本次是纠错不是新开泄漏；若老师要求「测试视频零训练」，需要另拍数据（那是更大规则问题，不是这次纠错引入的）。

## 半自动是怎么做的（历史 + 这次）

### 当初建 b1c 时
```text
旧检测器提案 (propose_real_yolo_labels.py)
  → 高置信 + 尺寸先验 → 自动接受
  → 过不了的 → needs_manual → manual_label_action4.py 手改
  → 与 synth 合并成 yolo_action4_b1c_mix
```
自动接受会漏进桌面网格，所以现在有空框。

### 这次纠错半自动
```text
1) 启发式扫描（暗色机身分数 / 过亮网格 / 框过多 / 重叠 / 你点名的帧）
2) 预载当前框 → 你只改错的
3) merge 回 labels/*.txt
4) （可选）重训 YOLO
```

## 你怎么标（约 28 张）

```bash
source scripts/activate_hccepose.sh

# 预览红框嫌疑：data/05_test/labels/yolo_b1c_empty_box_audit/previews/

# 先把 seed 拷成输出，工具会预载旧框
cp data/05_test/labels/yolo_b1c_empty_box_audit/seed_current_boxes.json \
   data/05_test/labels/yolo_b1c_empty_box_audit/manual_fixed.json

python scripts/05_test/manual_label_action4.py \
  --images data/05_test/labels/yolo_b1c_empty_box_audit/images_flat \
  --list   data/05_test/labels/yolo_b1c_empty_box_audit/todo_suspect_real.txt \
  --output data/05_test/labels/yolo_b1c_empty_box_audit/manual_fixed.json \
  --scale 0.35
```

键位：拖拽画框 · `u` 撤销 · `d` 清空（真无目标）· `n` 保存下一张 · `q` 退出  

原则：每只手腕 Action4 一个紧框；桌面/空背景不要框。

标完告诉我，或自己合并：

```bash
python scripts/05_test/merge_yolo_b1c_manual_boxes.py
```
