#!/usr/bin/env python3
"""S10 Phase1: pack PRESENT_PARTIAL crops for visibility/supervision re-label only.

Does NOT ask to re-place corners. Loads existing amodal_v1 labels, copies crops,
writes contact sheet + instructions + a ready command for relabel_s10_visibility.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--amodal",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/amodal_v1/all.jsonl"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/05_test/labels/s10_partial_vis_relabel"),
    )
    args = ap.parse_args()

    rows = [
        r
        for r in load_jsonl(args.amodal)
        if r.get("object_state") == "PRESENT_PARTIAL"
    ]
    out = args.out
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)

    meta = []
    names = []
    tiles = []
    for i, r in enumerate(rows):
        src = Path(r.get("abs_path") or r.get("crop_image") or "")
        if not src.exists():
            print("MISSING", src)
            continue
        name = f"{i:02d}_{src.name}"
        dst = crops / name
        shutil.copy2(src, dst)
        names.append(name)
        entry = dict(r)
        entry["relabel_crop"] = str(dst)
        entry["orig_crop"] = str(src)
        meta.append(entry)

        im = cv2.imread(str(dst))
        if im is None:
            continue
        # draw existing corners + index
        c = np.asarray(r.get("corners_2d_amodal") or r.get("corners_2d"), dtype=np.float64)
        for j, (x, y) in enumerate(c):
            cv2.circle(im, (int(x), int(y)), 3, (0, 255, 255), -1)
            cv2.putText(im, str(j), (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(
            im,
            f"{r.get('sequence_id')} f{r.get('frame_idx')}",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 255),
            1,
        )
        tiles.append(cv2.resize(im, (192, 192)))

    # contact sheet
    if tiles:
        cols = 8
        rows_n = (len(tiles) + cols - 1) // cols
        canvas = np.zeros((rows_n * 192, cols * 192, 3), dtype=np.uint8)
        for i, t in enumerate(tiles):
            rr, cc = divmod(i, cols)
            canvas[rr * 192 : (rr + 1) * 192, cc * 192 : (cc + 1) * 192] = t
        cv2.imwrite(str(out / "CONTACT_partial_vis.jpg"), canvas)

    (out / "todo_partial.txt").write_text("\n".join(names) + "\n")
    (out / "meta_partial.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    (out / "seed_labels.json").write_text(
        json.dumps({m["relabel_crop"] if False else Path(m["relabel_crop"]).name: m for m in meta}, indent=2, ensure_ascii=False)
        + "\n"
    )
    # friendlier seed keyed by crop filename
    seed = {}
    for m in meta:
        seed[Path(m["relabel_crop"]).name] = {
            "corners_2d_amodal": m.get("corners_2d_amodal") or m.get("corners_2d"),
            "visibility": m.get("visibility") or [1] * 8,
            "supervision_mask": m.get("supervision_mask") or [1] * 8,
            "object_state": m.get("object_state"),
            "sequence_id": m.get("sequence_id"),
            "track_id": m.get("track_id"),
            "frame_idx": m.get("frame_idx"),
            "schema_id": m.get("schema_id"),
            "bbox_definition": m.get("bbox_definition"),
            "xyxy_frame": m.get("xyxy_frame"),
            "abs_path_orig": m.get("orig_crop"),
        }
    (out / "seed_labels.json").write_text(json.dumps(seed, indent=2, ensure_ascii=False) + "\n")

    readme = f"""# S10 PARTIAL 可见性返修包

共 {len(meta)} 张 PRESENT_PARTIAL。角点坐标已有，**只改 visibility / supervision_mask**。

## 规则（签署 schema）

- visibility=1：该角在图像上真实可见（裸机机身 AABB 角）
- visibility=0：被手/物体遮挡或出画，不可见
- supervision_mask=0：你不确定位置时忽略（不进强监督）
- 不确定就 mask，不要为「满 8」硬猜

## 启动标注

```bash
source scripts/activate_hccepose.sh
python scripts/05_test/relabel_s10_visibility.py \\
  --crops {crops} \\
  --list  {out / 'todo_partial.txt'} \\
  --seed  {out / 'seed_labels.json'} \\
  --output {out / 'amodal_partial_vis_fixed.json'} \\
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

键位：`0-7` 选角 · `v` 切换可见 · `i` 切换监督 · `n` 下一张 · `q` 退出

接触表：`{out / 'CONTACT_partial_vis.jpg'}`
"""
    (out / "README.md").write_text(readme)
    print(json.dumps({"n": len(meta), "out": str(out), "contact": str(out / "CONTACT_partial_vis.jpg")}, indent=2))


if __name__ == "__main__":
    main()
