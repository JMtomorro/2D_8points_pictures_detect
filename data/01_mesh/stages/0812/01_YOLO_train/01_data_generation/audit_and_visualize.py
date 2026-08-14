#!/usr/bin/env python3
"""Audit YOLO labels and create an annotated dataset contact sheet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    image_paths = sorted((root / "source_renders/images").glob("*.png"))
    issues, object_count, area_fracs, tiles = [], 0, [], []
    for i, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        lines = (root / f"source_renders/labels/{image_path.stem}.txt").read_text().strip().splitlines()
        for line in lines:
            values = [float(x) for x in line.split()]
            if len(values) != 5 or int(values[0]) != 0 or not all(0 <= x <= 1 for x in values[1:]):
                issues.append({"file": image_path.name, "line": line})
                continue
            _, cx, cy, bw, bh = values
            object_count += 1
            area_fracs.append(bw * bh)
            x1, y1, x2, y2 = int((cx-bw/2)*w), int((cy-bh/2)*h), int((cx+bw/2)*w), int((cy+bh/2)*h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (30, 240, 30), 2)
        if i in (0, 5, 11, 23, 35, 47, 52, 59):
            cv2.putText(image, image_path.stem, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
            tiles.append(image)
    if issues:
        raise RuntimeError(issues[:3])
    rows=[]
    for i in range(0, len(tiles), 4):
        rows.append(np.hstack(tiles[i:i+4]))
    sheet=np.vstack(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)
    report={
        "status":"pass", "images":len(image_paths), "objects":object_count,
        "bbox_area_fraction":{"min":min(area_fracs),"mean":sum(area_fracs)/len(area_fracs),"max":max(area_fracs)},
        "all_labels_normalized_and_in_bounds":True,
    }
    (root / "dataset_qa.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

