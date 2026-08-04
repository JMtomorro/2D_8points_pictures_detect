# S10 PARTIAL 可见性返修包

共 32 张 PRESENT_PARTIAL。角点坐标已有，**只改 visibility / supervision_mask**。

## 规则（签署 schema）

- visibility=1：该角在图像上真实可见（裸机机身 AABB 角）
- visibility=0：被手/物体遮挡或出画，不可见
- supervision_mask=0：你不确定位置时忽略（不进强监督）
- 不确定就 mask，不要为「满 8」硬猜

## 启动标注

```bash
source scripts/activate_hccepose.sh
python scripts/05_test/relabel_s10_visibility.py \
  --crops data/05_test/labels/s10_partial_vis_relabel/crops \
  --list  data/05_test/labels/s10_partial_vis_relabel/todo_partial.txt \
  --seed  data/05_test/labels/s10_partial_vis_relabel/seed_labels.json \
  --output data/05_test/labels/s10_partial_vis_relabel/amodal_partial_vis_fixed.json \
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

键位：`0-7` 选角 · `v` 切换可见 · `i` 切换监督 · `n` 下一张 · `q` 退出

接触表：`data/05_test/labels/s10_partial_vis_relabel/CONTACT_partial_vis.jpg`
