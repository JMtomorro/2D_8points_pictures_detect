#!/usr/bin/env python3
"""Count detector false positives on an all-empty-label synthetic validation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.01)
    args = parser.parse_args()
    images = sorted(Path(args.images).glob("v14_garment_hn_val_*"))
    model = YOLO(args.weights)
    results = model.predict([str(path) for path in images], imgsz=640, conf=args.conf, max_det=20, device=args.device, batch=16, verbose=False)
    details, total = [], 0
    for path, result in zip(images, results):
        count = 0 if result.boxes is None else len(result.boxes)
        confidences = [] if result.boxes is None else [float(value) for value in result.boxes.conf.cpu().tolist()]
        total += count
        details.append({"image": path.name, "false_positive_count": count, "confidences": confidences})
    report = {
        "weights": args.weights,
        "threshold": args.conf,
        "images": len(images),
        "images_with_false_positive": sum(item["false_positive_count"] > 0 for item in details),
        "false_positive_boxes": total,
        "mean_false_positive_boxes_per_image": total / max(len(images), 1),
        "ground_truth_policy": "all images are audited synthetic empty-label garment hard negatives",
        "details": details,
    }
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "details"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
