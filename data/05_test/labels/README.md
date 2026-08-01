# labels/ · 真实角点标注工作区

实体文件在此目录。外层 `data/05_test/real_corner_*` 为指向此处的软链接。

| 内容 | 说明 |
|------|------|
| `real_corner_labels.json` + `real_corner_label_crops/` | 早期真实 GT |
| `real_corner_spaced_labels.json` + `real_corner_indep_spaced_crops/` | spaced 可见角 |
| `real_corner_hard_todo_crops_pad120/` + `*_top32*` | pad1.20 难帧队列 |
| `VIEW_BB8_real_id_refs/` | 编号参考 crop 源 |
| `real_corner_val_ids.txt` | holdout id |

用法见 `../DOC_最新用法.md` §4。
