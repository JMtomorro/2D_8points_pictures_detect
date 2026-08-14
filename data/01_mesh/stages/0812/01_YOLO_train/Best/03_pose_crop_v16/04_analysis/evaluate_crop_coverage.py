#!/usr/bin/env python3
"""Evaluate whether pose crops contain real GT boxes; this is not detector IoU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(gt, crop):
    x1, y1 = max(gt[0], crop[0]), max(gt[1], crop[1])
    x2, y2 = min(gt[2], crop[2]), min(gt[3], crop[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(area(gt), 1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.98)
    args = parser.parse_args()

    gt = json.loads(Path(args.gt).read_text())
    predictions = json.loads(Path(args.predictions).read_text())
    by_frame = {int(item["frame"]): item for item in predictions}
    scores = []
    area_ratios = []
    details = {}
    for frame_text, gt_boxes in gt["frames"].items():
        frame = int(frame_text)
        crops = [item["xyxy"] for item in by_frame[frame]["boxes"]]
        frame_scores = []
        for gt_box in gt_boxes:
            candidates = [(coverage(gt_box, crop), crop) for crop in crops]
            score, crop = max(candidates, default=(0.0, None), key=lambda item: item[0])
            scores.append(score)
            frame_scores.append(score)
            if crop is not None:
                area_ratios.append(area(crop) / max(area(gt_box), 1e-9))
        details[frame_text] = {"coverage": frame_scores, "crop_count": len(crops)}

    report = {
        "metric": "intersection(gt, crop) / area(gt)",
        "threshold": args.threshold,
        "instances": len(scores),
        "passed": sum(score >= args.threshold for score in scores),
        "pass_fraction": sum(score >= args.threshold for score in scores) / max(len(scores), 1),
        "mean_coverage": sum(scores) / max(len(scores), 1),
        "min_coverage": min(scores, default=0.0),
        "mean_crop_to_gt_area_ratio": sum(area_ratios) / max(len(area_ratios), 1),
        "details": details,
        "limitation": "Only four manually boxed frames/eight instances; use as a regression guard, not a production estimate.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "instances", "passed", "pass_fraction", "mean_coverage", "min_coverage",
        "mean_crop_to_gt_area_ratio")}, indent=2))


if __name__ == "__main__":
    main()
