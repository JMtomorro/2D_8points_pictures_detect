#!/usr/bin/env python3
"""Fuse synthetic-trained detector outputs with fixed wrist spatial proposals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1e-9)


def center_in_rois(box, rois):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in rois)


def nms(detections, threshold=0.45):
    remaining = sorted(detections, key=lambda item: item["confidence"], reverse=True)
    kept = []
    while remaining:
        chosen = remaining.pop(0)
        kept.append(chosen)
        remaining = [item for item in remaining if iou(chosen["xyxy"], item["xyxy"]) < threshold]
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", action="append", required=True)
    parser.add_argument("--roi-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-det", type=int, default=4)
    args = parser.parse_args()
    sources = [json.loads(Path(path).read_text()) for path in args.predictions]
    roi_frames = json.loads(Path(args.roi_predictions).read_text())
    if any(len(source) != len(roi_frames) for source in sources):
        raise ValueError("prediction streams have different frame counts")
    frames = []
    for index in range(len(roi_frames)):
        rois = roi_frames[index]["wrist_rois"]
        candidates = []
        for source_index, source in enumerate(sources):
            for detection in source[index]["boxes"]:
                item = dict(detection)
                item["source_model"] = source_index
                if center_in_rois(item["xyxy"], rois):
                    candidates.append(item)
        chosen = nms(candidates)[: args.max_det]
        chosen.sort(key=lambda item: item["xyxy"][0])
        frames.append({"frame": index, "count": len(chosen), "boxes": chosen, "wrist_rois": rois})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(frames, indent=2) + "\n")
    print(json.dumps({"frames": len(frames), "detections": sum(frame["count"] for frame in frames)}))


if __name__ == "__main__":
    main()
