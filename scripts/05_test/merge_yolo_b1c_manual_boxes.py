#!/usr/bin/env python3
"""Merge manual Action4 boxes JSON back into yolo_action4_b1c_mix label txts."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2


def xyxy_to_yolo(xyxy, w, h):
    x1, y1, x2, y2 = map(float, xyxy)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
    return cx, cy, bw / w, bh / h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manual",
        type=Path,
        default=Path("data/05_test/labels/yolo_b1c_empty_box_audit/manual_fixed.json"),
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/03_network/yolo_action4_b1c_mix"),
    )
    ap.add_argument(
        "--seed-meta",
        type=Path,
        default=Path("data/05_test/labels/yolo_b1c_empty_box_audit/seed_current_boxes.json"),
        help="has split field per image",
    )
    args = ap.parse_args()

    manual = json.loads(args.manual.read_text())
    seed = json.loads(args.seed_meta.read_text()) if args.seed_meta.exists() else {}
    bak = args.dataset / "labels_bak_before_empty_fix"
    if not bak.exists():
        shutil.copytree(args.dataset / "labels", bak)

    n = 0
    for name, rec in manual.items():
        boxes = rec.get("boxes_xyxy") or []
        split = (seed.get(name) or {}).get("split")
        if split is None:
            # search
            hits = list((args.dataset / "images").rglob(name))
            if not hits:
                print("WARN missing image", name)
                continue
            split = hits[0].parent.name
        img = cv2.imread(str(args.dataset / "images" / split / name))
        if img is None:
            print("WARN unreadable", name)
            continue
        h, w = img.shape[:2]
        lab = args.dataset / "labels" / split / (Path(name).stem + ".txt")
        lines = []
        for b in boxes:
            cx, cy, bw, bh = xyxy_to_yolo(b, w, h)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        lab.write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    print(json.dumps({"merged": n, "manual": str(args.manual), "backup_labels": str(bak)}, indent=2))


if __name__ == "__main__":
    main()
